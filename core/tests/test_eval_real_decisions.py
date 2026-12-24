"""The real Decisions logged after E (Amendment 1g item 9): build, replay through the decision runner with a stub backend, seal and
score. No database, no model; every logged decision is invented."""

from __future__ import annotations

import json
from datetime import timedelta
from types import SimpleNamespace

import pytest

from elicitation_fixtures import CLOSED, bank_files, write_jsonl
from splinter.eval import decision_runner as dr
from splinter.eval import decisions as dec
from splinter.eval import real_decisions as rd
from splinter.eval.mqa_score import wilson
from file_modes import owner_only

AS_OF = CLOSED + timedelta(microseconds=1)


def entry(n: int, decided: str = "2026-01-13T09:00:00+00:00", chosen: int = 0, **over) -> dict:
    return {"id": f"log-zzid{n}", "decided_at": decided, "logged_at": "2026-02-01T09:00:00+00:00", "scenario": f"Synthetic zzscene number {n}.",
            "options": [f"zzfirst {n}", f"zzsecond {n}"], "chosen": chosen} | over


def build(tmp_path, capsys, rows, name="", seed=None):
    log = write_jsonl(tmp_path / f"log{name}.jsonl", rows)
    items, answers = tmp_path / f"items{name}.jsonl", tmp_path / f"answers{name}.jsonl"
    argv = ["build", "--log", str(log), "--elicitation-closed", CLOSED.isoformat(), "--items-out", str(items), "--answers-out", str(answers)]
    rc = rd.main(argv + (["--seed", str(seed)] if seed is not None else []))
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert "zz" not in out.out + out.err  # no text, id or answer is printed
    printed = json.loads(out.out)
    return SimpleNamespace(items=items, answers=answers, count=printed.pop("items"), **printed)


def read(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


class Stub:
    """An arm that answers the letter `pick` gives for each item."""

    def __init__(self, arm, pick):
        self.arm, self.pick = arm, pick
        self.template = SimpleNamespace(sha256="t" * 64)

    def reply(self, item, as_of):
        assert as_of == AS_OF
        return {"reply_text": self.pick(item)}


def run(tmp_path, built, arm, pick):
    items, sha = dr.load_items(built.items, built.items_sha256)
    out = tmp_path / f"real_{arm}.jsonl"
    dr.run_decisions(items, out, backend=Stub(arm, pick), items_sha256=sha, as_of=dr.check_item_set(items, dr.REAL_SET))
    return out


def score_args(built, seal, outs, report) -> list[str]:
    return ["score", "--items", str(built.items), "--expect-items-sha256", built.items_sha256, "--answers", str(built.answers),
            "--expect-answers-sha256", built.answers_sha256, "--seal", str(seal), *[x for a, p in outs.items() for x in ("--replies", f"{a}={p}")],
            "--report-out", str(report)]


def two_arms(tmp_path, capsys, built):
    """E0 always answers what was done; E3 answers the other letter once, breaks the format once and misses one item."""
    done = {r["id"]: r["chosen"] for r in read(built.answers)}
    order = sorted(done)

    def e3(item):
        if item.id == order[0]:
            return "BA"[done[item.id] == "B"] + ". no"
        return "Hard to say." if item.id == order[1] else f"{done[item.id]}. yes"

    outs = {"E0": run(tmp_path, built, "E0", lambda i: f"{done[i.id]}. yes"), "E3": run(tmp_path, built, "E3", e3)}
    rows = [r for r in read(outs["E3"]) if r["id"] != order[2]]
    write_jsonl(outs["E3"], rows)
    seal = tmp_path / "seal.json"
    assert rd.main(["seal", *[x for a, p in outs.items() for x in ("--replies", f"{a}={p}")], "--out", str(seal)]) == 0
    capsys.readouterr()
    return outs, seal


def test_build_run_seal_score_end_to_end(tmp_path, capsys):
    built = build(tmp_path, capsys, [entry(n, chosen=n % 2) for n in range(5)])
    outs, seal = two_arms(tmp_path, capsys, built)
    report = tmp_path / "report.json"
    assert rd.main(score_args(built, seal, outs, report)) == 0
    got = json.loads(report.read_text(encoding="utf-8"))
    printed = capsys.readouterr().out
    assert got["n"] == 5 and got["descriptive"] and got["item_set"] == "real_decisions" and got["as_of"] == AS_OF.isoformat()
    assert got["arms"]["E0"] == {"agreed": 5, "n": 5, "share": 1.0, "wilson95": list(wilson(5, 5)), "replies": 5, "coverage": 1.0, "format_breaks": 0}
    assert got["arms"]["E3"] == {"agreed": 2, "n": 5, "share": 0.4, "wilson95": list(wilson(2, 5)), "replies": 4, "coverage": 0.8, "format_breaks": 1}
    assert not any("family" in k or "p_" in k for k in got)
    assert "zz" not in report.read_text() + printed and not any(r["id"] in report.read_text() + printed for r in read(built.items))
    for p in (built.items, built.answers, seal, report):
        assert owner_only(p)


def test_the_items_hold_no_answer_and_no_time_of_a_decision(tmp_path, capsys):
    built = build(tmp_path, capsys, [entry(n, chosen=1) for n in range(6)])
    rows = read(built.items)
    assert all(set(r) == {"id", "scenario", "options", "item_set", "as_of"} for r in rows)
    text = built.items.read_text(encoding="utf-8")
    assert "chosen" not in text and "2026-01-13" not in text and "2026-02-01" not in text and "zzid" not in text
    assert [r["id"] for r in rows] == sorted(r["id"] for r in rows)


def test_the_option_order_is_random_reproducible_and_the_answer_follows_it(tmp_path, capsys):
    rows = [entry(n, chosen=0) for n in range(40)]
    a = build(tmp_path, capsys, rows, "a", seed=1)
    b = build(tmp_path, capsys, rows, "b", seed=1)
    c = build(tmp_path, capsys, rows, "c", seed=2)
    assert a.items.read_bytes() == b.items.read_bytes() and a.answers.read_bytes() == b.answers.read_bytes()
    assert a.items.read_bytes() != c.items.read_bytes()
    assert {r["chosen"] for r in read(a.answers)} == {"A", "B"}  # always writing the chosen option first gives nothing away
    done = {r["id"]: r["chosen"] for r in read(a.answers)}
    assert all(r["options"][done[r["id"]].lower()].startswith("zzfirst") for r in read(a.items))
    more = build(tmp_path, capsys, [*rows, entry(99)], "d", seed=1)  # a longer log does not redraw the earlier items
    assert set(a.items.read_text().splitlines()) <= set(more.items.read_text().splitlines())


def test_decisions_made_up_to_e_are_left_out_and_counted(tmp_path, capsys):
    rows = [entry(0, decided="2026-01-11T09:00:00+00:00"), entry(1, decided=CLOSED.isoformat()), entry(2, decided="2026-01-12T01:00:00+02:00"),
            entry(3, decided=AS_OF.isoformat())]
    built = build(tmp_path, capsys, rows)
    assert built.count == 1 and built.left_out == {"decided_at_or_before_E": 3} and built.logged == 4
    assert "number 3" in read(built.items)[0]["scenario"]


@pytest.mark.parametrize("bad,match", [
    ({"logged_at": "2026-01-12T09:00:00+00:00"}, "logged_at is before"), ({"decided_at": "2026-01-13T09:00:00"}, "time zone"),
    ({"decided_at": "zzsoon"}, "not an ISO 8601"), ({"chosen": True}, "chosen must be 0 or 1"), ({"chosen": 2}, "chosen must be"),
    ({"options": ["zzsame", "zzSAME "]}, "the same"), ({"options": ["zzonly"]}, "two options"), ({"scenario": " "}, "non-empty"),
    ({"note": "zzextra"}, "exactly the fields"), ({"id": "log-zzid0"}, "repeated id"),
])
def test_a_bad_log_line_is_refused_by_number_and_nothing_is_written(tmp_path, capsys, bad, match):
    log = write_jsonl(tmp_path / "log.jsonl", [entry(0), entry(1) | bad])
    items, answers = tmp_path / "items.jsonl", tmp_path / "answers.jsonl"
    assert rd.main(["build", "--log", str(log), "--elicitation-closed", CLOSED.isoformat(), "--items-out", str(items), "--answers-out", str(answers)]) == 2
    err = capsys.readouterr().err
    assert "log line 2" in err and match in err and "zz" not in err
    assert not items.exists() and not answers.exists()


def test_an_empty_log_reports_zero(tmp_path, capsys):
    built = build(tmp_path, capsys, [])
    assert built.count == 0
    report = tmp_path / "report.json"
    assert rd.main(["score", "--items", str(built.items), "--expect-items-sha256", built.items_sha256, "--answers", str(built.answers),
                    "--expect-answers-sha256", built.answers_sha256, "--report-out", str(report)]) == 0
    assert json.loads(report.read_text())["n"] == 0 and '"n": 0' in capsys.readouterr().out


def test_score_refuses_a_wrong_sha_a_changed_reply_and_an_arm_left_out(tmp_path, capsys):
    built = build(tmp_path, capsys, [entry(n) for n in range(4)])
    outs, seal = two_arms(tmp_path, capsys, built)
    report = tmp_path / "report.json"
    for name in ("items_sha256", "answers_sha256"):
        wrong = SimpleNamespace(**vars(built) | {name: "0" * 64})
        assert rd.main(score_args(wrong, seal, outs, report)) == 2
        assert "refusing" in capsys.readouterr().err
    assert rd.main(score_args(built, seal, {"E0": outs["E0"]}, report)) == 2
    assert "none left out" in capsys.readouterr().err
    outs["E0"].write_text(outs["E0"].read_text() + "\n")
    assert rd.main(score_args(built, seal, outs, report)) == 2
    assert "changed after sealing" in capsys.readouterr().err and not report.exists()


def test_the_two_sets_cannot_be_taken_for_each_other(tmp_path, capsys):
    built = build(tmp_path, capsys, [entry(n) for n in range(3)])
    f = bank_files(tmp_path)

    def runner(items, sha, *extra):
        rc = dr.main(["run", "--arm", "E0", "--items", str(items), "--expect-items-sha256", sha, "--freeze-manifest", str(tmp_path / "nofreeze.json"),
                      "--expect-freeze-sha256", "0" * 64, "--owner-id", "o", "--claims-json", "c", "--base-model", "m", "--adapter", "a",
                      "--out", str(tmp_path / "o.jsonl"), *extra])
        assert rc == 2
        return capsys.readouterr().err

    held = ("--as-of", "2026-01-15T12:00:00+00:00", "--heldout-manifest", str(f.manifest))
    assert "not the registered held-out bank" in runner(built.items, built.items_sha256, *held)
    assert "--heldout-manifest is required" in runner(built.items, built.items_sha256, "--as-of", "2026-01-15T12:00:00+00:00")
    assert "takes only the items" in runner(f.items, f.items_sha, "--item-set", "real_decisions")
    assert "takes no --as-of" in runner(built.items, built.items_sha256, "--item-set", "real_decisions", *held[:2])
    assert "not the published" in runner(built.items, "0" * 64, "--item-set", "real_decisions")
    assert "--as-of is required" in runner(f.items, f.items_sha, *held[2:])
    # past the set checks, the route fails only on the freeze manifest these arguments leave out
    assert "frozen manifest cannot be read" in runner(built.items, built.items_sha256, "--item-set", "real_decisions")

    # replies to the held-out bank are not scored as real Decisions
    items, sha = dr.load_items(f.items, f.items_sha)
    held_out = tmp_path / "held_e0.jsonl"
    dr.run_decisions(items, held_out, backend=SimpleNamespace(arm="E0", reply=lambda i, a: {"reply_text": "A"}), items_sha256=sha, as_of=AS_OF)
    seal = tmp_path / "seal.json"
    assert rd.main(["seal", "--replies", f"E0={held_out}", "--out", str(seal)]) == 0
    assert rd.main(score_args(built, seal, {"E0": held_out}, tmp_path / "r.json")) == 2
    assert "3 rows are not replies" in capsys.readouterr().err
    # nor real replies against the held-out bank
    real = run(tmp_path, built, "E0", lambda i: "A")
    bank = dec.Bank(dec.load_items(f.items), {i.id: dec.Answer("A", "A") for i in items}, {"E0": dec.load_replies(real)})
    with pytest.raises(dec.DecisionsError, match="outside the held-out bank"):
        dec.score(bank)


def test_outputs_are_refused_inside_the_public_repo_and_never_overwritten(tmp_path, capsys):
    built = build(tmp_path, capsys, [entry(0)])
    argv = ["build", "--log", str(tmp_path / "log.jsonl"), "--elicitation-closed", CLOSED.isoformat()]
    assert rd.main(argv + ["--items-out", str(built.items), "--answers-out", str(tmp_path / "new.jsonl")]) == 2
    assert not (tmp_path / "new.jsonl").exists()
    from pathlib import Path

    inside = Path(__file__).parent / "zz_must_not_exist.jsonl"
    assert rd.main(argv + ["--items-out", str(tmp_path / "i2.jsonl"), "--answers-out", str(inside)]) == 2
    assert not inside.exists() and not (tmp_path / "i2.jsonl").exists()
