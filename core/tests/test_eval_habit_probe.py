"""The habit probe: build, replay through the decision runner with a stub backend, seal and score. No database, no model; every
situation and answer is invented."""

from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from elicitation_fixtures import CLOSED, bank_files, write_jsonl
from splinter.eval import decision_runner as dr
from splinter.eval import habit_probe as hp
from splinter.eval import real_decisions as rd
from splinter.eval.mqa_score import wilson

AS_OF = CLOSED + timedelta(microseconds=1)
# h0, h1, h2 depart from habit; h3, h4 as usual; h5 no habit; h6 no answer line; h7 no choice; h8 no usual
ANSWERS = [("h0", "B", "A"), ("h1", "B", "A"), ("h2", "A", "B"), ("h3", "A", "A"), ("h4", "B", "B"), ("h5", "A", "none")]


def item(n: int, **over) -> dict:
    return {"id": f"h{n}", "domain": "zzdomain", "scenario": f"Synthetic zzscene number {n}.", "options": {"A": f"zzfirst {n}", "B": f"zzsecond {n}"}} | over


def answer(i, choice, usual, **over) -> dict:
    return {"item": i, "choice": choice, "usual": usual, "reason": "zzreason", "at": "2026-02-01T09:00:00+00:00"} | over


def build_argv(src, out) -> list[str]:
    return ["build", "--items", str(src), "--expect-sha256", hashlib.sha256(Path(src).read_bytes()).hexdigest(), "--elicitation-closed", CLOSED.isoformat(), "--items-out", str(out)]


def build(tmp_path, capsys, rows):
    out = tmp_path / "run_items.jsonl"
    assert hp.main(build_argv(write_jsonl(tmp_path / "items.jsonl", rows), out)) == 0
    said = capsys.readouterr()
    assert "zz" not in said.out + said.err
    got = json.loads(said.out)
    return SimpleNamespace(items=out, count=got.pop("items"), **got)


def run(tmp_path, built, arm, letters: dict):
    """An arm that answers `letters[id]`; an id it lacks gets no row."""
    items, sha = dr.load_items(built.items, built.items_sha256)
    out = tmp_path / f"habit_{arm}.jsonl"
    backend = SimpleNamespace(arm=arm, template=SimpleNamespace(sha256="t" * 64), reply=lambda i, a: {"reply_text": letters.get(i.id, "Hm.")})
    dr.run_decisions(items, out, backend=backend, items_sha256=sha, as_of=dr.check_item_set(items, dr.HABIT_SET))
    write_jsonl(out, [r for r in map(json.loads, out.read_text().splitlines()) if r["id"] in letters])
    return out


def seal_args(outs, out) -> list[str]:
    return ["seal", *[x for a, p in outs.items() for x in ("--replies", f"{a}={p}")], "--out", str(out)]


def score_args(built, answers, seal, outs, report) -> list[str]:
    return ["score", "--items", str(built.items), "--expect-items-sha256", built.items_sha256, "--answers", str(answers), "--seal", str(seal),
            *[x for a, p in outs.items() for x in ("--replies", f"{a}={p}")], "--report-out", str(report)]


def setup(tmp_path, capsys, answers=None):
    built = build(tmp_path, capsys, [item(n) for n in range(9)])
    habit = {i: (u if u != "none" else "B") for i, _, u in ANSWERS}
    # E3: right on h0 and h3, the habit on h1, a format break on h2, nothing for h4, "A." on h5; h6 to h8 are not scored
    e3 = {"h0": "B. yes", "h1": "A.", "h2": "Hard to say.", "h3": "A.", "h5": "A.", "h6": "A."}
    outs = {"E0": run(tmp_path, built, "E0", habit), "E3": run(tmp_path, built, "E3", e3)}
    seal = tmp_path / "seal.json"
    assert hp.main(seal_args(outs, seal)) == 0
    rows = [answer(*a) for a in ANSWERS] + [answer("h7", None, "A"), answer("h8", "A", "")] if answers is None else answers
    capsys.readouterr()
    return built, outs, seal, write_jsonl(tmp_path / "answers.jsonl", rows)


def rate(name, k, n):
    return {name: k, "n": n, "share": k / n, "wilson95": list(wilson(k, n))}


def test_build_keeps_order_and_marks_the_set_without_answers(tmp_path, capsys):
    built = build(tmp_path, capsys, [item(2), item(1, extra="zzignored")])
    rows = [json.loads(x) for x in built.items.read_text().splitlines()]
    assert rows[0] == {"id": "h2", "scenario": "Synthetic zzscene number 2.", "options": {"a": "zzfirst 2", "b": "zzsecond 2"}, "item_set": "habit_probe",
                       "as_of": AS_OF.isoformat()}
    assert [r["id"] for r in rows] == ["h2", "h1"] and "zzignored" not in built.items.read_text() and built.count == 2
    assert built.items.stat().st_mode & 0o777 == 0o600 and not list(tmp_path.glob("answers*"))


@pytest.mark.parametrize("bad,match", [
    ({"options": {"a": "zz", "b": "zzz"}}, "options"), ({"options": {"A": "zzsame", "B": "zzSAME "}}, "the same"), ({"domain": " "}, "non-empty"),
    ({"scenario": 3}, "non-empty"), ({"id": "h0"}, "repeated id"),
])
def test_a_bad_item_is_refused_by_line(tmp_path, capsys, bad, match):
    out = tmp_path / "run_items.jsonl"
    assert hp.main(build_argv(write_jsonl(tmp_path / "items.jsonl", [item(0), item(1) | bad]), out)) == 2
    err = capsys.readouterr().err
    assert "items line 2" in err and match in err and "zz" not in err and not out.exists()


def test_outputs_are_refused_inside_the_public_repo(tmp_path, capsys):
    inside = Path(__file__).parent / "zz_must_not_exist.jsonl"
    assert hp.main(build_argv(write_jsonl(tmp_path / "items.jsonl", [item(0)]), inside)) == 2
    assert not inside.exists()


def test_every_figure_by_hand_and_the_report_holds_no_private_content(tmp_path, capsys):
    built, outs, seal, answers = setup(tmp_path, capsys)
    report = tmp_path / "report.json"
    assert hp.main(score_args(built, answers, seal, outs, report)) == 0
    text = report.read_text() + capsys.readouterr().out
    got = json.loads(report.read_text())
    assert got["n"] == 6 and got["unanswered"] == 3 and got["descriptive"] and got["item_set"] == "habit_probe" and got["as_of"] == AS_OF.isoformat()
    assert got["owner"] == {"departures": 3, "same_as_usual": 2, "no_usual": 1, "chose_usual": rate("picked", 2, 5)}
    # E0 repeats the habit: wrong on every departure, right as usual; on h5 (no habit) it says B, the Owner A
    assert got["arms"]["E0"] == {"all": rate("agreed", 2, 6), "departure": rate("agreed", 0, 3), "same_as_usual": rate("agreed", 2, 2),
                                 "picked_usual": rate("picked", 5, 5), "replies": 6, "coverage": 1.0, "format_breaks": 0}
    assert got["arms"]["E3"] == {"all": rate("agreed", 3, 6), "departure": rate("agreed", 1, 3), "same_as_usual": rate("agreed", 1, 2),
                                 "picked_usual": rate("picked", 2, 5), "replies": 5, "coverage": 5 / 6, "format_breaks": 1}
    assert not any(k.startswith("p_") or "family" in k for k in got)
    assert "zz" not in text and "Synthetic" not in text and not any(f'"h{n}"' in text for n in range(9))
    assert report.stat().st_mode & 0o777 == 0o600


def test_empty_subsets_are_null(tmp_path, capsys):
    built, outs, seal, answers = setup(tmp_path, capsys, [answer("h5", "A", "none")])
    report = tmp_path / "report.json"
    assert hp.main(score_args(built, answers, seal, outs, report)) == 0
    got = json.loads(report.read_text())
    null = {"agreed": 0, "n": 0, "share": None, "wilson95": None}
    assert got["n"] == 1 and got["unanswered"] == 8
    assert got["arms"]["E0"]["departure"] == null and got["arms"]["E0"]["same_as_usual"] == null and got["owner"]["chose_usual"]["share"] is None
    write_jsonl(answers, [])
    assert hp.main(score_args(built, answers, seal, outs, tmp_path / "none.json")) == 0
    got = json.loads((tmp_path / "none.json").read_text())
    assert got["n"] == 0 and got["arms"]["E0"]["coverage"] is None and got["arms"]["E0"]["all"] == null


@pytest.mark.parametrize("bad,match", [
    (answer("h0", "A", "A"), "answered twice"), (answer("zznope", "A", "A"), "not an item"), (answer("h1", "a", "A"), "choice must be"),
    (answer("h1", "A", "zzoften"), "choice must be"), (answer("h1", "none", "A"), "choice must be"),
])
def test_bad_answers_are_refused_by_line(tmp_path, capsys, bad, match):
    built, outs, seal, answers = setup(tmp_path, capsys, [answer("h0", "A", "A"), bad])
    report = tmp_path / "report.json"
    assert hp.main(score_args(built, answers, seal, outs, report)) == 2
    err = capsys.readouterr().err
    assert "answers line 2" in err and match in err and "zz" not in err and not report.exists()


def test_a_tampered_reply_is_refused_before_the_answers_are_opened(tmp_path, capsys):
    built, outs, seal, _ = setup(tmp_path, capsys)
    outs["E0"].write_text(outs["E0"].read_text() + "\n")
    assert hp.main(score_args(built, tmp_path / "no_such_answers.jsonl", seal, outs, tmp_path / "r.json")) == 2
    assert "changed after sealing" in capsys.readouterr().err


def test_only_the_four_registered_arms(tmp_path, capsys):
    built, outs, seal, answers = setup(tmp_path, capsys)
    for arm in ("E1", "E2", "Cø", "Clen", "W2", "B1", "B2", "B3"):
        rc = dr.main(["run", "--item-set", "habit_probe", "--arm", arm, "--items", str(built.items), "--expect-items-sha256", built.items_sha256,
                      "--freeze-manifest", "f", "--expect-freeze-sha256", "0" * 64, "--owner-id", "o", "--claims-json", "c", "--base-model", "m",
                      "--adapter", "a", "--out", str(tmp_path / "o.jsonl")])
        assert rc == 2 and "only, not" in capsys.readouterr().err
    assert hp.main(seal_args({"B1": outs["E0"]}, tmp_path / "s.json")) == 2
    assert "not an arm of the habit_probe set" in capsys.readouterr().err


def test_the_sets_cannot_be_taken_for_each_other(tmp_path, capsys):
    built, outs, seal, answers = setup(tmp_path, capsys)
    f = bank_files(tmp_path)
    log = write_jsonl(tmp_path / "log.jsonl", [{"id": "d1", "decided_at": "2026-01-13T09:00:00+00:00", "logged_at": "2026-02-01T09:00:00+00:00",
                                                "scenario": "Synthetic logged one.", "options": ["go", "stay"], "chosen": 0}])
    real = tmp_path / "real_items.jsonl"
    assert rd.main(["build", "--log", str(log), "--elicitation-closed", CLOSED.isoformat(), "--items-out", str(real),
                    "--answers-out", str(tmp_path / "real_answers.jsonl")]) == 0
    capsys.readouterr()

    def runner(items, *extra):
        rc = dr.main(["run", "--arm", "E0", "--items", str(items), "--expect-items-sha256", dr.ea.file_sha256(items), "--freeze-manifest", "nofreeze",
                      "--expect-freeze-sha256", "0" * 64, "--owner-id", "o", "--claims-json", "c", "--base-model", "m", "--adapter", "a",
                      "--out", str(tmp_path / "o.jsonl"), *extra])
        assert rc == 2
        return capsys.readouterr().err

    for items, item_set in ((built.items, "real_decisions"), (real, "habit_probe"), (f.items, "habit_probe")):
        assert f"--item-set {item_set} takes only the items" in runner(items, "--item-set", item_set)
    assert "not the registered held-out bank" in runner(built.items, "--as-of", "2026-01-15T12:00:00+00:00", "--heldout-manifest", str(f.manifest))
    assert "takes no --as-of" in runner(built.items, "--item-set", "habit_probe", "--as-of", "2026-01-15T12:00:00+00:00")
    assert "frozen manifest cannot be read" in runner(built.items, "--item-set", "habit_probe")
    # a habit seal and set are not scored as real Decisions, nor a real-Decisions seal as the probe
    assert rd.main(["score", "--items", str(built.items), "--expect-items-sha256", built.items_sha256, "--answers", str(answers),
                    "--expect-answers-sha256", "0" * 64, "--seal", str(seal), "--replies", f"E0={outs['E0']}", "--report-out", str(tmp_path / "r.json")]) == 2
    assert "takes only the items" in capsys.readouterr().err
    other = tmp_path / "real_seal.json"
    assert rd.main(seal_args(outs, other)) == 0
    assert hp.main(score_args(built, answers, other, outs, tmp_path / "r.json")) == 2
    assert "not made by `habit_probe seal`" in capsys.readouterr().err


def test_build_refuses_items_that_are_not_the_registered_file(tmp_path, capsys):
    src, out = write_jsonl(tmp_path / "items.jsonl", [item(0)]), tmp_path / "run.jsonl"
    argv = build_argv(src, out)
    write_jsonl(src, [item(1)])
    assert hp.main(argv) == 2
    said = capsys.readouterr()
    assert not out.exists() and "--expect-sha256" in said.err and "zz" not in said.out + said.err
