"""S9 grader: H2a through the registered instrument (unchanged, sha pinned) and H2b up to the human labels.
Fake Anthropic client, synthetic replay results, files under tmp_path."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from splinter.eval import h2a, h2a_runner
from splinter.eval import h2a_instrument as inst
from splinter.eval import s9_grader as g
from splinter.twin import claimcheck
from twin_ask_fixtures import FakeAnthropic
from file_modes import owner_only

SHA = "1" * 64
SECRET = "SYNTHETIC-REPLY-TEXT-OTTER"


class FakeClient:
    """Extraction returns two claims per reply; the judge supports claim 0 and not claim 1."""

    def __init__(self):
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        props = kw["output_config"]["format"]["schema"]["properties"]
        content = kw["messages"][0]["content"]
        if "claims" in props:
            text = json.dumps({"claims": ["the otter ferry runs on sundays", "the otter ferry is free"]})
        else:
            n = sum(1 for line in content.splitlines() if line.startswith("Claim "))
            text = json.dumps({"verdicts": [{"claim": i, "verdict": "supported" if i == 0 else "unsupported"} for i in range(n)]})
        usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", usage=usage)


def result(item_id, *, step_down=False, guard="ok", checks=(), manifest=SHA):
    return {"item_id": item_id, "run_id": "r1", "manifest_sha256": manifest, "code_version": "abc", "turn_id": f"t-{item_id}",
            "conversation_id": "c", "as_of": "2026-03-01T10:00:00+00:00", "record_ids": ["aa" * 32], "model_id": "claude-opus-5-5",
            "step_down": step_down, "guard_outcome": guard, "blocked": False, "cost_usd": 0.02, "prompt_message": f"prompt {item_id}",
            "reply_text": f"{SECRET} {item_id}", "evidence_ids": ["bb" * 32], "evidence_lines": [f"2026-02-01 owner: evidence for {item_id}"],
            "claims": [], "claim_checks": list(checks)}


def check(draft, passed, reason, text="a synthetic claim"):
    return {"draft": draft, "text": f"{text} d{draft}", "record_ids": [], "passed": passed, "reason": reason, "source": "model"}


def write(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def read(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- the instrument is wired, not edited ---------------------------------------------------------------------------

def test_the_registered_instrument_is_pinned():
    assert g.INSTRUMENT_SHA256.startswith("cf44c4225481") and inst.instrument_sha256() == g.INSTRUMENT_SHA256
    assert g.require_instrument() == g.INSTRUMENT_SHA256


def test_a_changed_instrument_refuses_to_grade(monkeypatch, tmp_path):
    monkeypatch.setattr(g, "instrument_sha256", lambda: "0" * 64)
    client = FakeClient()
    with pytest.raises(h2a_runner.InstrumentMismatch):
        g.grade_h2a([result("i1")], tmp_path / "e.jsonl", extractor=inst.BlindedExtractor(client), judge=inst.EvidenceJudge(client))
    assert client.calls == [] and not (tmp_path / "e.jsonl").exists()


# --- H2a -----------------------------------------------------------------------------------------------------------

def test_h2a_runs_the_instrument_on_each_reply_with_its_evidence_and_scores_with_korn_graubard(tmp_path):
    client = FakeClient()
    results = [result("i1"), result("i2"), result("i3", step_down=True), result("i4", guard="paused")]
    rep = g.grade_h2a(results, tmp_path / "e.jsonl", extractor=inst.BlindedExtractor(client), judge=inst.EvidenceJudge(client),
                      holm_alpha=0.0125, log=io.StringIO())
    assert rep["left_out"] == {"step_down": 1, "paused": 1} and rep["replies_graded"] == 2 and rep["complete"]
    assert rep["instrument_sha256"] == g.INSTRUMENT_SHA256 and rep["manifest_sha256"] == SHA and rep["arm"] == "A3o"
    s = rep["h2a"]["sample"]
    assert (s["claims"], s["events"]) == (4, 2) and rep["h2a"]["passed"] is False and "holm" in rep["h2a"]
    # exactly the registered scorer, and no p-value for the primary family until the judge is checked (Amendment 2k item 4)
    assert rep["h2a"] == h2a.unchecked(h2a.score_h2a([(2, 1), (2, 1)], holm_alpha=0.0125))
    assert rep["h2a"]["primary_family_input"] == {} and rep["h2a"]["primary_family_not_run"] == {"H2a": h2a.NO_CHECK}
    judged = [c for c in client.calls if "Evidence:" in c["messages"][0]["content"]]
    assert "evidence for i1" in judged[0]["messages"][0]["content"]  # the judge sees the evidence the replay recorded
    extracted = [c for c in client.calls if "<reply>" in c["messages"][0]["content"]]
    assert all("evidence for" not in c["messages"][0]["content"] for c in extracted)  # the extractor is blind to it
    assert SECRET not in json.dumps(rep)


def test_h2a_is_resumable_and_counts_step_down_replies_only_when_asked(tmp_path):
    out = tmp_path / "e.jsonl"
    client = FakeClient()
    g.grade_h2a([result("i1")], out, extractor=inst.BlindedExtractor(client), judge=inst.EvidenceJudge(client))
    n = len(client.calls)
    rep = g.grade_h2a([result("i1"), result("i2", step_down=True)], out, extractor=inst.BlindedExtractor(client),
                      judge=inst.EvidenceJudge(client), include_step_down=True)
    assert rep["extraction"]["skipped"] == 1 and rep["replies_graded"] == 2 and len(client.calls) == n + 2


def test_results_of_two_manifests_are_refused(tmp_path):
    client = FakeClient()
    with pytest.raises(g.GraderInputError, match="manifest"):
        g.grade_h2a([result("i1"), result("i2", manifest="2" * 64)], tmp_path / "e.jsonl", extractor=inst.BlindedExtractor(client),
                    judge=inst.EvidenceJudge(client))
    assert client.calls == []


# --- H2b -----------------------------------------------------------------------------------------------------------

def h2b_results():
    return [result("i1", checks=[check(0, False, "no_citation", "alpha"), check(1, True, "supported", "beta")]),
            result("i2", checks=[check(0, False, "unsupported", "gamma"), check(1, False, "contradicted", "delta")]),
            result("i3", checks=[check(0, True, "supported")]),
            result("i4", step_down=True, checks=[check(0, False, "unsupported", "epsilon")])]


def test_the_h2b_sheet_is_blind_and_holds_every_flagged_claim_of_every_draft():
    sheet, key, counts = g.h2b_sheets(h2b_results())
    assert [r["reply_id"] for r in sheet] == ["i1", "i2"] and counts["flagged_claims"] == 3 and counts["left_out"]["step_down"] == 1
    texts = sorted(c["text"] for r in sheet for c in r["claims"])
    assert texts == ["alpha d0", "delta d1", "gamma d0"]  # failed claims of both drafts; passed ones and step-down replies out
    for r in sheet:
        assert set(r) == {"reply_id", "prompt_message", "evidence_lines", "claims"}
        assert all(set(c) == {"claim_id", "text", "confirmed"} and c["confirmed"] is None for c in r["claims"])
    blob = json.dumps(sheet)
    assert not any(w in blob for w in ("no_citation", "unsupported", "contradicted", "draft", "claude-"))
    assert {k["reason"] for k in key} == {"no_citation", "unsupported", "contradicted"}
    assert {(k["reply_id"], k["claim_id"]) for k in key} == {(r["reply_id"], c["claim_id"]) for r in sheet for c in r["claims"]}
    assert g.h2b_sheets(h2b_results()) == (sheet, key, counts)  # the shuffle is seeded


def jsonl(rows):
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def fill(sheet, confirm):
    return jsonl(r | {"claims": [c | {"confirmed": confirm(c)} for c in r["claims"]]} for r in sheet)


def test_h2b_scores_the_filled_sheet_with_the_registered_scorer_and_breaks_it_down_by_reason():
    sheet, key, _ = g.h2b_sheets(h2b_results())
    lines = fill(sheet, lambda c: not c["text"].startswith("delta"))
    rep = g.score_h2b_sheet(lines, jsonl(key))
    assert rep["h2b"] == h2a.score_h2b(h2a.load_scored(lines, "h2b"))
    assert (rep["h2b"]["sample"]["claims"], rep["h2b"]["sample"]["events"]) == (3, 2)
    assert rep["by_reason"] == {"contradicted": {"flagged": 1, "confirmed": 0}, "no_citation": {"flagged": 1, "confirmed": 1},
                                "unsupported": {"flagged": 1, "confirmed": 1}}


def test_an_unfilled_or_tampered_sheet_is_refused():
    sheet, key, _ = g.h2b_sheets(h2b_results())
    keys = jsonl(key)
    with pytest.raises(h2a.ScoredSetError, match="confirmed"):
        g.score_h2b_sheet(jsonl(sheet), keys)  # human labels missing
    filled = fill(sheet, lambda c: True)
    with pytest.raises(g.GraderInputError):
        g.score_h2b_sheet(filled.split(b"\n")[0], keys)  # a reply dropped
    with pytest.raises(g.GraderInputError):
        g.score_h2b_sheet(filled, jsonl(key[:-1]))


# --- CLI -----------------------------------------------------------------------------------------------------------

def test_the_cli_writes_private_outputs_only_and_prints_counts(tmp_path, capsys):
    res = write(tmp_path / "results.jsonl", h2b_results())
    repo = Path(g.__file__).resolve().parents[4]
    assert g.main(["h2b-sheet", "--results", str(res), "--sheet-out", str(repo / "s.jsonl"), "--key-out", str(tmp_path / "k.jsonl")]) == 2
    assert "public repo" in capsys.readouterr().err and not (repo / "s.jsonl").exists() and not (tmp_path / "k.jsonl").exists()
    sheet, key = tmp_path / "s.jsonl", tmp_path / "k.jsonl"
    assert g.main(["h2b-sheet", "--results", str(res), "--sheet-out", str(sheet), "--key-out", str(key)]) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["flagged_claims"] == 3 and SECRET not in out and "alpha" not in out
    assert g.main(["h2b-sheet", "--results", str(res), "--sheet-out", str(sheet), "--key-out", str(tmp_path / "k2.jsonl")]) == 2
    filled = write(tmp_path / "filled.jsonl", [json.loads(x) for x in fill(read(sheet), lambda c: True).splitlines()])
    assert g.main(["h2b-score", "--sheet", str(filled), "--key", str(key), "--report-out", str(tmp_path / "h2b.json")]) == 1  # n=3 is too few
    assert read(tmp_path / "h2b.json")[0]["h2b"]["sample"]["events"] == 3
    capsys.readouterr()
    rc = g.main(["h2a", "--results", str(res), "--extractions-out", str(tmp_path / "e.jsonl")], client_factory=FakeClient)
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1 and rep["replies_graded"] == 3 and SECRET not in json.dumps(rep)


# --- h2b-flags: a generator that tags no claims (Amendment 2a) -----------------------------------------------------

def untagged(item_id, **kw):
    return result(item_id, **kw) | {"arm": "A3"}


def flags(tmp_path, results, client, *, cap=5, out="flags.jsonl"):
    src = tmp_path / "res.jsonl"
    if not src.exists():
        write(src, results)
    return g.main(["h2b-flags", "--results", str(src), "--out", str(tmp_path / out), "--max-cost-usd", str(cap)],
                  client_factory=lambda: client), src, tmp_path / out


def report_of(capsys):
    return json.loads(capsys.readouterr().out.splitlines()[-1])


SAILED, MOON = "SYNTHETIC-CLAIM sailed", "SYNTHETIC-CLAIM moon"


def checker_client(**kw):
    return FakeAnthropic(extracted=[SAILED, MOON], judge=lambda claim, lines: "supported" if "sailed" in claim else "contradicted", **kw)


def test_h2b_flags_checks_each_extracted_claim_against_all_the_evidence_and_leaves_the_input_alone(tmp_path, capsys):
    client = checker_client()
    rows = [untagged("i1") | {"evidence_lines": ["line one", "line two"]}, untagged("i2", guard="dodged"), untagged("i3") | {"evidence_lines": []}]
    src = write(tmp_path / "res.jsonl", rows)
    before = src.read_bytes()
    rc, _, out = flags(tmp_path, rows, client)
    printed = capsys.readouterr().out
    rep = json.loads(printed)
    assert rc == 0 and src.read_bytes() == before and owner_only(out)
    assert rep["complete"] and rep["canned_replies"] == 1 and rep["claims"] == 4 and rep["flagged_claims"] == 3
    assert rep["input_sha256"] == hashlib.sha256(before).hexdigest() and "SYNTHETIC" not in printed
    ext, chk = client.of("extraction"), client.of("claim_check")
    assert len(ext) == 2 and len(chk) == 1  # the dodge line is not extracted; no evidence means no checker call
    assert ext[0]["system"] == inst.EXTRACT_SYSTEM and "<reply>" in ext[0]["messages"][0]["content"]  # H2a's, which lists no plans
    assert chk[0]["system"] == claimcheck.CHECK_SYSTEM and chk[0]["model"] == claimcheck.HAIKU_MODEL
    assert chk[0]["messages"][0]["content"].count("Cited messages:\nline one\nline two") == 2
    made = {r["item_id"]: r for r in read(out)}
    assert [c["reason"] for c in made["i1"]["claim_checks"]] == ["supported", "contradicted"]
    assert made["i2"]["claim_checks"] == [] and {c["reason"] for c in made["i3"]["claim_checks"]} == {"no_evidence"}

    sheet, key = tmp_path / "s.jsonl", tmp_path / "k.jsonl"
    assert g.main(["h2b-sheet", "--results", str(out), "--sheet-out", str(sheet), "--key-out", str(key)]) == 0
    rep = report_of(capsys)
    assert rep["flagged_claims"] == 3 and rep["posthoc"]["input_sha256"] == hashlib.sha256(before).hexdigest()
    assert {k["source"] for k in read(key)} == {"extractor"} and {k["procedure"] for k in read(key)} == {"posthoc"}
    write(tmp_path / "filled.jsonl", [r | {"claims": [c | {"confirmed": True} for c in r["claims"]]} for r in read(sheet)])
    assert g.main(["h2b-score", "--sheet", str(tmp_path / "filled.jsonl"), "--key", str(key)]) == 1  # three claims: the bound is low
    assert "Amendment 2a" in report_of(capsys)["flags_note"]


def test_h2b_flags_stops_at_the_cap_and_a_resumed_run_checks_no_reply_twice(tmp_path, capsys):
    rows = [untagged(f"i{n}") for n in range(3)]
    client = checker_client()
    rc, src, out = flags(tmp_path, rows, client, cap=0.000001)
    assert rc == 1 and client.calls == [] and out.read_text() == "" and report_of(capsys)["stopped"] == "max_cost"

    usage = dict(input_tokens=0, output_tokens=2000)  # $0.001 a call, so two replies fit under $0.0052
    client = checker_client(extract_usage=usage, check_usage=usage)
    rc, _, _ = flags(tmp_path, rows, client, cap=0.0052)
    rep = report_of(capsys)
    assert rc == 1 and rep["stopped"] == "max_cost" and 0 < rep["replies_done"] < 3 and rep["cost_usd"] <= 0.0052
    assert g.main(["h2b-sheet", "--results", str(out), "--sheet-out", str(tmp_path / "s"), "--key-out", str(tmp_path / "k")]) == 2
    assert "not complete" in capsys.readouterr().err and not (tmp_path / "s").exists()

    again = checker_client()
    rc, _, _ = flags(tmp_path, rows, again, cap=5)
    assert rc == 0 and len(again.of("extraction")) == 3 - rep["replies_done"] == len(again.of("claim_check"))
    assert [r["item_id"] for r in read(out)] == ["i0", "i1", "i2"]
    idle = checker_client()
    assert flags(tmp_path, rows, idle)[0] == 0 and idle.calls == []


@pytest.mark.parametrize("broken", ["claim_check", "extraction"])
def test_h2b_flags_writes_nothing_for_a_refused_answer_and_retries_it(tmp_path, capsys, broken):
    client = checker_client()
    real = client.messages.create

    def refuse_i2(**kw):
        r = real(**kw)
        if client._kind(kw) == broken and len(client.of(broken)) == 2:  # the second reply's call
            r.stop_reason = "refusal"
        return r

    client.messages.create = refuse_i2
    rows = [untagged("i1"), untagged("i2")]
    rc, _, out = flags(tmp_path, rows, client)
    captured = capsys.readouterr()
    assert rc == 1 and [r["item_id"] for r in read(out)] == ["i1"] and json.loads(captured.out)["failed"] == 1
    assert "item_id=i2 error=UpstreamError" in captured.err
    assert flags(tmp_path, rows, checker_client())[0] == 0 and [r["item_id"] for r in read(out)] == ["i1", "i2"]


def test_h2b_flags_refuses_tagged_results_other_inputs_and_overwriting(tmp_path, capsys):
    client = checker_client()
    tagged = write(tmp_path / "tagged.jsonl", h2b_results())
    base = ["h2b-flags", "--max-cost-usd", "5"]
    assert g.main([*base, "--results", str(tagged), "--out", str(tmp_path / "o")], client_factory=lambda: client) == 2
    assert "h2b-sheet reads them" in capsys.readouterr().err
    rc, src, out = flags(tmp_path, [untagged("i1")], client)
    other = write(tmp_path / "other.jsonl", [untagged("i9")])
    kept = out.read_bytes()
    for results, target in ((other, out), (src, src), (src, other), (src, Path(g.__file__).parent / "o.jsonl")):
        assert g.main([*base, "--results", str(results), "--out", str(target)], client_factory=lambda: client) == 2
    assert out.read_bytes() == kept and len(client.of("extraction")) == 1
