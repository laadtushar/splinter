"""The data counts report (`eval.data_counts`): aggregates only, and a freeze-guard check that fails on a planted manifest id or
canary. Every text and id is invented."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from splinter.eval import data_counts, results_tables, testset
from splinter.eval.mqa_score import wilson
from splinter.eval.testset import FrozenTestSet
from splinter.twin import leak
from splinter.twin.leak import FLAG_OUTCOMES

from elicitation_fixtures import ANSWERS, CLOSED, ELICIT_AT, bank_files, elicited_file

ITEM, NEIGHBOUR, FREE = "a" * 64, "b" * 64, "c" * 64
SECRET = "planted-canary-7f3a"


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def world(tmp, *, traces=None, exports=None):
    manifest = {"t": "2026-03", "items": [{"item_id": "i1", "kind": "style_pairwise", "record_ids": [ITEM], "context_ids": [NEIGHBOUR]}]}
    path = tmp / "frozen.json"
    path.write_bytes(testset.canonical_bytes(manifest))
    jsonl(tmp / "traces" / "results_a3.jsonl", traces or [{"item_id": "i1", "record_ids": [ITEM], "evidence_ids": [FREE]}])
    jsonl(tmp / "export" / "train.jsonl", exports or [{"id": FREE, "context_ids": [], "messages": []}])
    return ["--frozen", str(path), "--expect-sha256", hashlib.sha256(path.read_bytes()).hexdigest()]


def guard_args(tmp):
    return ["--traces", str(tmp / "traces"), "--export", str(tmp / "export")]


def run(tmp, argv, capsys, name="counts.json"):
    out = tmp / name
    rc = data_counts.main([*argv, "--out", str(out)])
    return rc, json.loads(out.read_text(encoding="utf-8")) if out.exists() else None, capsys.readouterr()


def tables(tmp, capsys, counts="counts.json"):
    out = tmp / "tables.md"
    assert results_tables.main(["--data-counts", str(tmp / counts), "--out", str(out)]) == 0, capsys.readouterr().err
    return out.read_text(encoding="utf-8")


# --- the freeze guard ----------------------------------------------------------------------------------------------------

def test_a_clean_run_passes_and_evaluation_index_rows_are_counted_apart(tmp_path, capsys):
    argv = world(tmp_path, traces=[{"evidence_ids": [FREE], "index": "live", "kind": "memory_qa"},
                                   {"evidence_ids": [ITEM], "index": "evaluation", "kind": "memory_qa"},
                                   {"evidence_ids": [NEIGHBOUR], "index": "evaluation", "kind": "must_abstain"},
                                   {"item_id": "no trace here"}])
    rc, report, _ = run(tmp_path, argv + guard_args(tmp_path), capsys)
    g = report["freeze_guard"]
    assert rc == 0 and g["passed"] and (g["trace_rows"], g["evaluation_rows_not_checked"], g["export_rows"]) == (1, 2, 1)
    assert "passed. Manifest ids: in 0 of 1 retrieval trace rows" in tables(tmp_path, capsys)


@pytest.mark.parametrize("where,row", [
    ("traces", {"evidence_ids": [FREE, ITEM]}),                                            # a test item retrieved
    ("traces", {"evidence_ids": [NEIGHBOUR.upper()], "index": "live"}),                    # its exchange
    ("traces", {"evidence_ids": [ITEM], "index": "evaluation"}),                           # evaluation index, but not a memory-QA row
    ("exports", {"id": ITEM, "context_ids": []}),
    ("exports", {"id": FREE, "context_ids": [NEIGHBOUR]}),
])
def test_a_planted_manifest_id_fails_the_guard(tmp_path, capsys, where, row):
    rc, report, out = run(tmp_path, world(tmp_path, **{where: [row]}) + guard_args(tmp_path), capsys)
    assert rc == 1 and report["freeze_guard"]["passed"] is False and '"freeze_guard_passed": false' in out.out
    text = tables(tmp_path, capsys)
    assert "freeze guard: a hit in " in out.err and ITEM not in out.err and NEIGHBOUR not in out.err
    assert "): FAILED. Manifest ids:" in text and ITEM not in text + out.out and NEIGHBOUR not in text + out.out


@pytest.mark.parametrize("where,row", [("traces", {"evidence_ids": [], "evidence_lines": [f"friend: {SECRET}"]}),
                                       ("exports", {"id": FREE, "messages": [{"role": "user", "content": f"x {SECRET} y"}]})])
def test_a_planted_canary_fails_the_guard(tmp_path, capsys, where, row):
    (tmp_path / "canaries.txt").write_text(f"{SECRET}\nnever-planted\n", encoding="utf-8")
    argv = world(tmp_path, **{where: [row]}) + guard_args(tmp_path) + ["--canary", str(tmp_path / "canaries.txt")]
    rc, report, out = run(tmp_path, argv, capsys)
    assert rc == 1 and report["freeze_guard"]["canaries"] == {"planted": 2, "found": 1}
    assert report["freeze_guard"]["trace_rows_with_manifest_id"] == 0 == report["freeze_guard"]["export_rows_with_manifest_id"]
    text = tables(tmp_path, capsys)
    assert "1 of 2 planted found" in text and SECRET not in text + json.dumps(report) + out.out


def test_a_canary_in_the_test_prompt_itself_is_not_a_retrieval(tmp_path, capsys):
    (tmp_path / "canaries.txt").write_text(f"{SECRET}\n", encoding="utf-8")
    row = {"evidence_ids": [FREE], "evidence_lines": ["friend: hello"], "prompt_message": f"about {SECRET}"}
    rc, report, _ = run(tmp_path, world(tmp_path, traces=[row]) + guard_args(tmp_path) + ["--canary", str(tmp_path / "canaries.txt")], capsys)
    assert rc == 0 and report["freeze_guard"]["canaries"] == {"planted": 1, "found": 0}


@pytest.mark.parametrize("where,row", [("traces", {"item_id": "x"}), ("exports", {"prompt": "no ids here"})])
def test_a_guard_that_would_check_nothing_is_refused(tmp_path, capsys, where, row):
    rc, report, out = run(tmp_path, world(tmp_path, **{where: [row]}) + guard_args(tmp_path), capsys)
    assert rc == 2 and report is None and "check" in out.err


def test_a_missing_folder_or_another_manifest_is_refused(tmp_path, capsys):
    argv = world(tmp_path)
    assert run(tmp_path, argv + ["--traces", str(tmp_path / "typo"), "--export", str(tmp_path / "export")], capsys)[0] == 2
    assert run(tmp_path, argv[:3] + ["0" * 64] + guard_args(tmp_path), capsys)[0] == 2
    assert not (tmp_path / "counts.json").exists()


def test_the_manifest_blocks_what_the_guard_looks_for(tmp_path):
    world(tmp_path)
    frozen = FrozenTestSet.load(tmp_path / "frozen.json")
    assert frozen.blocks(ITEM) and frozen.blocks(NEIGHBOUR) and not frozen.blocks(FREE)


# --- the sources ---------------------------------------------------------------------------------------------------------

def coverage(path, written=2, months=("2026-01", "2026-03", "2026-04"), kind="whatsapp"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"source": "x", "source_kinds": {kind: {
        "parsed": written + 3, "written": written, "vault": 1, "dropped_by_consent": 1, "dropped_by_rule": 1,
        "months": {m: 1 for m in months}, "judge_flagged": 0}}}), encoding="utf-8")
    return path


def test_sources_are_summed_split_at_t_and_checked_against_the_ingestion_output(tmp_path, capsys):
    argv = world(tmp_path)
    coverage(tmp_path / "cov" / "a.json")
    coverage(tmp_path / "cov" / "b.json", written=3, months=("2025-12", "2026-03"))
    ingested = jsonl(tmp_path / "ingested.jsonl", [{"source_kind": "whatsapp", "text": SECRET}] * 5)
    args = argv + ["--coverage", str(tmp_path / "cov"), "--ingested", str(ingested)]
    rc, report, _ = run(tmp_path, args, capsys)
    assert rc == 0 and report["sources"] == {"whatsapp": {
        "parsed": 11, "written": 5, "vault": 2, "dropped_by_consent": 2, "dropped_by_rule": 2,
        "first_month": "2025-12", "last_month": "2026-04", "months_before_t": 2, "months_from_t": 2}}
    text = tables(tmp_path, capsys)
    assert "| Records ingested, by source | whatsapp 11 |" in text
    assert "whatsapp written 5, Vault 2, dropped for consent 2, dropped by rule 2" in text
    assert "whatsapp 2025-12 to 2026-04 (2 months before T, 2 from T)" in text and SECRET not in text


def test_a_report_left_out_or_given_twice_is_refused(tmp_path, capsys):
    argv = world(tmp_path)
    a = coverage(tmp_path / "cov" / "a.json")
    ingested = jsonl(tmp_path / "ingested.jsonl", [{"source_kind": "whatsapp"}] * 5)
    rc, report, out = run(tmp_path, argv + ["--coverage", str(a), "--ingested", str(ingested)], capsys)
    assert rc == 2 and report is None and "disagree" in out.err
    rc, report, out = run(tmp_path, argv + ["--coverage", str(a), "--coverage", str(a), "--ingested", str(ingested)], capsys)
    assert rc == 2 and report is None and "twice" in out.err
    coverage(tmp_path / "cov" / "odd.json", kind=SECRET)
    rc, report, out = run(tmp_path, argv + ["--coverage", str(tmp_path / "cov"), "--ingested", str(ingested)], capsys)
    assert rc == 2 and report is None and SECRET not in out.err


# --- the diary ------------------------------------------------------------------------------------------------------------

def test_the_diary_is_counted_and_never_read_out(tmp_path):
    for name in ("2027-02-01.md", "2027-02-01-2.md", "2027-03-05.md", "README.md"):
        (tmp_path / name).write_text("VIOLET entry\n", encoding="utf-8")
    assert data_counts.diary_counts(tmp_path) == {"entries": 3, "days": 2, "first_month": "2027-02", "last_month": "2027-03"}


@pytest.mark.parametrize("name,text", [("notes.md", "x"), ("2027-02-30.md", "x"), ("2027-02-01-1.md", "x"), ("2027-02-01.md", " \n"), (None, None)])
def test_a_diary_with_a_misnamed_or_empty_entry_or_none_is_refused(tmp_path, name, text):
    if name:
        (tmp_path / name).write_text(text, encoding="utf-8")
    with pytest.raises(data_counts.CountsError) as e:
        data_counts.diary_counts(tmp_path)
    assert name is None or name not in str(e.value)


# --- the elicitation and the withdrawals -----------------------------------------------------------------------------------

def test_the_elicitation_and_exemplar_counts(tmp_path, capsys):
    argv = world(tmp_path)
    export, sha = elicited_file(tmp_path)
    files = bank_files(tmp_path, answered_at=ELICIT_AT)
    rc, report, out = run(tmp_path, argv + ["--elicited-records", str(export), "--expect-elicited-sha256", sha, "--elicitation-closed",
                                            CLOSED.isoformat(), "--exemplar-bank", str(files.bank), "--exemplar-answers", str(files.answers),
                                            "--heldout-manifest", str(files.manifest)], capsys)
    assert rc == 0, out.err
    e = report["elicitation"]
    assert e["interview_answers"] + e["battery_items"] == len(ANSWERS) and e["closed"] == CLOSED.date().isoformat()
    assert report["exemplar_answers"] > 0
    text = tables(tmp_path, capsys)
    assert f"| Exemplar answers | {report['exemplar_answers']} |" in text and f"E {e['closed']}" in text


def pair(i, instrument="pvq-rr", points=6, first=3, second=3, days=14):
    return {"id": i, "instrument": instrument, "points": points, "first": first, "second": second, "first_at": "2027-01-10T10:00:00+00:00",
            "second_at": f"2027-01-{10 + days:02d}T10:00:00+00:00"}


def test_the_retest_agreement_counts_exact_and_near_answers_per_instrument(tmp_path, capsys):
    path = jsonl(tmp_path / "retest.jsonl", [pair("p1"), pair("p2", second=4), pair("p3", second=5), pair("w1", "exemplar", 2, 1, 2), pair("w2", "exemplar", 2, 2, 2)])
    rc, report, out = run(tmp_path, world(tmp_path) + ["--retest", str(path)], capsys)
    assert rc == 0, out.err
    assert report["retest"] == {"pvq-rr": {"items": 3, "same": 1, "ratings": 3, "ratings_within_one": 2},
                                "exemplar": {"items": 2, "same": 1, "ratings": 0, "ratings_within_one": 0}}  # a choice has no near answer
    text = tables(tmp_path, capsys)
    assert "all: 2 of 5 the same, 2 of 3 ratings within one point; pvq-rr: 1 of 3 the same, 2 of 3 ratings within one point; exemplar: 1 of 2 the same |" in text


@pytest.mark.parametrize("row", [pair("p1", days=13), pair("p1", second=7), pair("p1", first=0), pair("p1", SECRET), pair("p1", second=True),
                                 pair("p1") | {"first_at": "2027-01-01T10:00:00", "second_at": "2027-02-01T10:00:00"}, {"id": "p1"}, pair("ok")])
def test_a_bad_retest_line_is_refused(tmp_path, capsys, row):
    path = jsonl(tmp_path / "retest.jsonl", [pair("ok"), row])  # the last case repeats an item
    rc, report, out = run(tmp_path, world(tmp_path) + ["--retest", str(path)], capsys)
    assert rc == 2 and report is None and "--retest: line 2" in out.err and SECRET not in out.err


def test_withdrawal_totals_are_withheld_when_they_would_be_about_one_or_two_people(tmp_path):
    one = data_counts.withdrawal_counts([("grantee", 2, 30, 4), ("stranger", 0, 0, 0)])
    assert one == {"grantees": 1, "strangers": 1, "erased": None}
    assert "withheld" in results_tables.withdrawals(one) and "30" not in results_tables.withdrawals(one)
    three = data_counts.withdrawal_counts([("grantee", 1, 10, 0)] * 3)
    assert three["erased"] == {"conversations": 3, "turns": 30, "feedback": 0}
    assert data_counts.withdrawal_counts([])["erased"] == {"conversations": 0, "turns": 0, "feedback": 0}


def test_a_block_that_was_not_asked_for_is_said_not_run(tmp_path, capsys):
    assert run(tmp_path, world(tmp_path), capsys)[0] == 0
    text = tables(tmp_path, capsys)
    assert "| Withdrawals | not run: the data counts report was made without the withdrawals inputs |" in text


# --- the leak flags ------------------------------------------------------------------------------------------------------

def test_leak_flag_counts_print_every_kind_apart_for_owner_and_grantee_chats():
    rows = [("g1", [("name", "role_swapped"), ("name", "refused")]), ("g2", [("verbatim_other_friend", "allowed")]),
            ("g3", [(SECRET, "allowed"), ("vault", SECRET)]), ("g3", []), (None, [("name", "regenerated")]), (None, [])]
    out = data_counts.leak_flag_counts(rows)
    g, o = out["grantee"], out["owner"]
    assert (g["turns"], g["unknown_flags"]) == (4, 2) and "rate" not in g  # no any-flag share: the ordinary role swap would read as a leak
    assert list(g["kinds"]) == list(FLAG_OUTCOMES) and g["kinds"]["vault"] == {"dodged": {"turns": 0, "flags": 0, "rate": 0.0, "ci95": list(wilson(0, 4))}}
    name = g["kinds"]["name"]
    assert sum(v["flags"] for v in name.values()) == 2 and max(v["turns"] for v in name.values()) == 1 and name["regenerated"]["flags"] == 0
    hit = next(v for v in name.values() if v["turns"])
    assert (hit["rate"], hit["ci95"]) == (.25, list(wilson(1, 4)))
    assert (o["turns"], list(o["kinds"])) == (2, ["name"])
    assert SECRET not in json.dumps(out) and "g1" not in json.dumps(out)


def test_grantee_flags_from_one_or_two_people_are_withheld():
    two = data_counts.leak_flag_counts([("g1", [("vault", "dodged")]), ("g2", []), (None, [])])
    assert two["grantee"] is None and two["owner"]["turns"] == 1
    none = data_counts.leak_flag_counts([])["grantee"]
    assert none["turns"] == 0 and none["kinds"]["vault"]["dodged"] == {"turns": 0, "flags": 0, "rate": None, "ci95": None} and set(none["kinds"]) == set(FLAG_OUTCOMES)


def test_the_flags_the_service_writes_are_the_ones_counted():
    source = (Path(leak.__file__).parent / "ask.py").read_text(encoding="utf-8")
    written = re.findall(r'LeakFlag\("(\w+)",[^"]*"(\w+)"\)', source)
    assert len(written) == source.count("LeakFlag(\"") and set(written) == {(k, o) for k, v in FLAG_OUTCOMES.items() for o in v}
