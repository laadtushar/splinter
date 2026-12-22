"""The held-out leak audit (Amendment 1g item 11). Invented text only."""

from __future__ import annotations

import hashlib
import json
import random
import stat
from pathlib import Path

import pytest

from splinter.eval import decisions as d
from splinter.eval import leak_audit as la
from splinter.eval import questions as q

CLOSED = "2026-01-12T00:00:00+00:00"
# h1 copies four words of an exemplar; h2 paraphrases one below both thresholds; h3 shares most content words with an interview answer;
# h4 copies four words of a rating's item; h5 matches nothing.
ITEMS = {
    "h1": "Zqone: you see the blue lantern by the harbour wall and wonder about buying tickets.",
    "h2": "Zqtwo: your neighbour wants to borrow a ladder over a weekend while painting.",
    "h3": "Zqthree: gardening tomatoes, basil, courgettes outside every morning.",
    "h4": "Zqfour: a colleague asks whether you enjoy crowded noisy parties downtown.",
    "h5": "Zqfive: the museum closes early and your train is late.",
}
BANK = {"version": "ex", "vignettes": [
    {"id": "e1", "scenario": "Zqex: somebody painted the blue lantern by the gate.", "options": {"a": "zqopt stay", "b": "go"}},
    {"id": "e2", "scenario": "Zqex: the person next door would like a loan of steps for Saturday.", "options": {"a": "yes", "b": "no"}},
]}
INTERVIEW = 'Asked "what do you do at dawn?", I answered:\nZqint gardening tomatoes and basil and courgettes, outside, each morning'
RATING = 'Asked how well "I enjoy crowded noisy parties downtown" describes me, I answered: Zqrate (2 of 5).'
CHOICE = 'Asked "a free hour", between "nap" and "swim", I chose: "swim".'


def _record(n: int, text: str) -> dict:
    return {"source_kind": "elicitation", "event_date": f"2026-01-10T09:{n:02d}:00+00:00", "author": "owner", "thread": "x", "text": text,
            "quotable": True, "trainable": True, "content_hash": hashlib.sha256(text.encode()).hexdigest()}


def _jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _argv(tmp: Path, *, items=None, bank=BANK, records=(INTERVIEW, RATING, CHOICE), out: Path | None = None, **override) -> list[str]:
    rows = [{"id": i, "scenario": s, "options": {"a": "x", "b": "y"}} for i, s in ITEMS.items()] if items is None else items
    items_path = _jsonl(tmp / "items.jsonl", rows)
    (tmp / "bank.json").write_text(json.dumps(bank), encoding="utf-8")
    elicited = _jsonl(tmp / "elicited.jsonl", [_record(n, t) for n, t in enumerate(records)])
    out = out or tmp
    args = {"items": str(items_path), "expect-items-sha256": _sha(items_path), "exemplar-bank": str(tmp / "bank.json"),
            "elicited-records": str(elicited), "expect-elicited-sha256": _sha(elicited), "elicitation-closed": CLOSED,
            "flagged-out": str(out / "flagged_items.txt"), "report-out": str(out / "leak_audit.json")} | override
    return [x for k, v in args.items() for x in (f"--{k}", v)]


def _no_text(text: str) -> None:
    assert "zq" not in text.casefold() and "lantern" not in text


def test_flags_count_each_source_apart_and_the_report_holds_no_text(tmp_path, capsys):
    assert la.main(_argv(tmp_path)) == 0
    out = capsys.readouterr()
    assert (tmp_path / "flagged_items.txt").read_text() == "h1\nh3\nh4\n"  # the four-word run, the shared words, the copied item
    rep = json.loads((tmp_path / "leak_audit.json").read_text())
    assert rep == json.loads(out.out)
    assert rep["flagged_items"] == 3 and rep["heldout_items"] == 5
    assert rep["flagged_by_source"] == {"exemplar": 1, "interview": 1, "questionnaire": 1}
    assert rep["source_texts"] == {"exemplar": 2, "interview": 1, "questionnaire": 2}
    assert rep["comparisons"] == {"exemplar": 10, "interview": 5, "questionnaire": 10}
    assert rep["thresholds"] == {"content_word_share": 0.5, "shared_run_words": 4}
    assert rep["sha256"] == {"items": _sha(tmp_path / "items.jsonl"), "exemplar_bank": _sha(tmp_path / "bank.json"),
                             "elicited_records": _sha(tmp_path / "elicited.jsonl"), "flagged_ids": _sha(tmp_path / "flagged_items.txt")}
    _no_text(out.out + out.err + (tmp_path / "leak_audit.json").read_text())
    assert all(stat.S_IMODE((tmp_path / n).stat().st_mode) == 0o600 for n in ("flagged_items.txt", "leak_audit.json"))
    assert la.main(_argv(tmp_path)) == 2 and "never overwrites" in capsys.readouterr().err


def test_the_screen_flags_exactly_what_the_question_tool_flags():
    rng = random.Random(7)
    vocab = "the a of you zed Person-0123abcd and buy sell walk rain tea Tea! ferry job loan friend go stay i".split()
    text = lambda lo, hi: " ".join(rng.choice(vocab) for _ in range(rng.randint(lo, hi)))
    held = {f"h{k}": text(1, 14) for k in range(150)}
    records = [text(1, 25) for _ in range(12)]
    want = {i for i, s in held.items() if any(q.flagged(q.overlap(s, r), threshold=0.5, max_run=4) for r in records)}
    assert la.audit(held, {"exemplar": records})["exemplar"] == want and 0 < len(want) < len(held)


def test_the_ids_file_feeds_the_sensitivity_run_and_an_empty_one_is_refused(tmp_path, capsys):
    assert la.main(_argv(tmp_path)) == 0
    items = _jsonl(tmp_path / "scored.jsonl", [{"id": i, "scenario": s, "contrast_seen": True, "riskier_option": "neither"} for i, s in ITEMS.items()])
    answers = _jsonl(tmp_path / "answers.jsonl", [{"id": i, "w1": "A", "w2": "A"} for i in ITEMS])
    replies = _jsonl(tmp_path / "E0.jsonl", [{"id": i, "choice": "A"} for i in ITEMS])
    assert d.main(["seal", "--replies", f"E0={replies}", "--out", str(tmp_path / "seal.json")]) == 0
    score = ["score", "--seal", str(tmp_path / "seal.json"), "--items", str(items), "--answers", str(answers), "--replies", f"E0={replies}"]
    assert d.main([*score, "--drop-flagged", str(tmp_path / "flagged_items.txt"), "--report-out", str(tmp_path / "r.json")]) == 0
    rep = json.loads((tmp_path / "r.json").read_text())
    assert rep["items"] == 2 and rep["sensitivity_run"]["flagged_items_dropped"] == 3
    assert rep["sensitivity_run"]["flagged_ids_sha256"] == json.loads((tmp_path / "leak_audit.json").read_text())["sha256"]["flagged_ids"]

    clean = tmp_path / "clean"
    clean.mkdir()
    assert la.main(_argv(clean, items=[{"id": "h5", "scenario": ITEMS["h5"]}])) == 0
    assert (clean / "flagged_items.txt").read_bytes() == b""
    capsys.readouterr()
    assert d.main([*score, "--drop-flagged", str(clean / "flagged_items.txt"), "--report-out", str(tmp_path / "r2.json")]) == 2
    assert "nothing was flagged" in capsys.readouterr().err and not (tmp_path / "r2.json").exists()


@pytest.mark.parametrize("change, message", [
    ({"items": []}, "holds no item"),
    ({"bank": {"version": "ex", "vignettes": []}}, "no exemplar text"),
    ({"records": ()}, "no Records"),
    ({"records": (RATING,)}, "no interview text"),
    ({"records": (INTERVIEW,)}, "no questionnaire text"),
    ({"records": (INTERVIEW, "Zqfree text of no instrument")}, "line 2"),
    ({"expect-items-sha256": "0" * 64}, "not the published"),
    ({"expect-elicited-sha256": "0" * 64}, "not the published"),
    ({"elicitation-closed": "2026-01-01T00:00:00+00:00"}, "dated after E"),
    ({"exemplar-bank": "/nonexistent/bank.json"}, "bank.json"),
    ({"items": [{"id": "h1", "scenario": "Zqok one"}, {"id": "h1", "scenario": "Zqok two"}]}, "line 2"),
    ({"items": [{"id": "h1\nh2", "scenario": "Zqok"}]}, "line 1"),
    ({"items": [{"id": "h1", "scenario": ""}]}, "line 1"),
])
def test_refusals_write_nothing_and_show_no_text(tmp_path, capsys, change, message):
    assert la.main(_argv(tmp_path, **change)) == 2
    got = capsys.readouterr()
    assert message in got.err and got.out == ""
    _no_text(got.err.replace(str(tmp_path), ""))
    assert not (tmp_path / "flagged_items.txt").exists() and not (tmp_path / "leak_audit.json").exists()


def test_a_line_that_is_not_json_is_named_by_number_only(tmp_path, capsys):
    argv = _argv(tmp_path)
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "h1", "scenario": "Zqok"}) + "\nZqsecret scenario {\n", encoding="utf-8")
    argv[argv.index("--items") + 1] = str(bad)
    argv[argv.index("--expect-items-sha256") + 1] = _sha(bad)
    assert la.main(argv) == 2
    err = capsys.readouterr().err
    assert "line 2: not JSON" in err and "Zqsecret" not in err


def test_outputs_inside_the_public_repo_are_refused(tmp_path, capsys):
    public = Path(__file__).resolve().parents[1]
    for flag in ("flagged-out", "report-out"):
        out = public / f"leak_audit_test_{flag}"
        assert la.main(_argv(tmp_path, **{flag: str(out)})) == 2
        assert "public repo" in capsys.readouterr().err and not out.exists()
        assert not (tmp_path / "flagged_items.txt").exists() and not (tmp_path / "leak_audit.json").exists()
