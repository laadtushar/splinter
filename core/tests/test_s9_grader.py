"""S9 grader: H2a through the registered instrument (unchanged, sha pinned) and H2b up to the human labels.
Fake Anthropic client, synthetic replay results, files under tmp_path."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from splinter.eval import h2a, h2a_runner
from splinter.eval import h2a_instrument as inst
from splinter.eval import s9_grader as g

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
    assert rep["h2a"] == h2a.score_h2a([(2, 1), (2, 1)], holm_alpha=0.0125)  # exactly the registered scorer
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


def fill(sheet, confirm):
    return [json.dumps(r | {"claims": [c | {"confirmed": confirm(c)} for c in r["claims"]]}) for r in sheet]


def test_h2b_scores_the_filled_sheet_with_the_registered_scorer_and_breaks_it_down_by_reason():
    sheet, key, _ = g.h2b_sheets(h2b_results())
    lines = fill(sheet, lambda c: not c["text"].startswith("delta"))
    rep = g.score_h2b_sheet(lines, [json.dumps(k) for k in key])
    assert rep["h2b"] == h2a.score_h2b(h2a.load_scored(lines, "h2b"))
    assert (rep["h2b"]["sample"]["claims"], rep["h2b"]["sample"]["events"]) == (3, 2)
    assert rep["by_reason"] == {"contradicted": {"flagged": 1, "confirmed": 0}, "no_citation": {"flagged": 1, "confirmed": 1},
                                "unsupported": {"flagged": 1, "confirmed": 1}}


def test_an_unfilled_or_tampered_sheet_is_refused():
    sheet, key, _ = g.h2b_sheets(h2b_results())
    keys = [json.dumps(k) for k in key]
    with pytest.raises(h2a.ScoredSetError, match="confirmed"):
        g.score_h2b_sheet([json.dumps(r) for r in sheet], keys)  # human labels missing
    filled = fill(sheet, lambda c: True)
    with pytest.raises(g.GraderInputError):
        g.score_h2b_sheet(filled[:1], keys)  # a reply dropped
    with pytest.raises(g.GraderInputError):
        g.score_h2b_sheet(filled, keys[:-1])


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
    filled = write(tmp_path / "filled.jsonl", [json.loads(x) for x in fill(read(sheet), lambda c: True)])
    assert g.main(["h2b-score", "--sheet", str(filled), "--key", str(key), "--report-out", str(tmp_path / "h2b.json")]) == 1  # n=3 is too few
    assert read(tmp_path / "h2b.json")[0]["h2b"]["sample"]["events"] == 3
    capsys.readouterr()
    rc = g.main(["h2a", "--results", str(res), "--extractions-out", str(tmp_path / "e.jsonl")], client_factory=FakeClient)
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1 and rep["replies_graded"] == 3 and SECRET not in json.dumps(rep)
