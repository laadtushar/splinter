"""The paper's results tables (`eval.results_tables`), made from reports the real scorers write over their own tests' synthetic data:
every registered hypothesis has a row, a missing report prints "not run", nothing per rater, per item or textual gets through, and the
same reports give the same bytes. Every text and id is invented."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
from collections import Counter
from types import SimpleNamespace

import pytest

pytest.importorskip("psycopg", reason="the scorers' fixtures need the `db` extra: pip install -e '.[db]'")

from splinter.eval import data_counts, decisions as dec, devset, h2a_sample, h2a_validation, habit_probe, leak_audit, real_decisions  # noqa: E402
from splinter.eval import h2a, mqa_score, opinions, probes, rating_score, results_tables, s9_grader, testset  # noqa: E402

import test_by_class as tbc  # noqa: E402
import test_eval_habit_probe as th  # noqa: E402
import test_eval_real_decisions as tr_real  # noqa: E402
import test_eval_decisions as td  # noqa: E402
import test_leak_audit as tla  # noqa: E402
import test_mqa_score as tm  # noqa: E402
import test_probes as tp  # noqa: E402
import test_rating_sittings_topic as ts  # noqa: E402
import test_rating_trials as tr  # noqa: E402
import test_style_items as tst  # noqa: E402
import test_s9_grader as tg  # noqa: E402
import test_voice_audit as ta  # noqa: E402

SECRET = "PLANTED-SECRET-g7"


def quiet(main, argv, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        rc = main([str(a) for a in argv], **kw)
    return rc, out.getvalue()


def _rating(d):
    world, public = ts.topic_world(threads=9)
    frozen, sha = _rating_manifest(d, world[4])
    key, files, _ = ts.build(world, tr.roster(9, 6), public_topics=public,  # own-writing topic trials, so H1t has numbers
                             provenance={"inputs_sha256": {"manifest": sha}})
    (d / "key.jsonl").write_bytes(key)
    (d / "ratings.jsonl").write_bytes(ts.rated(key, files, p_a0=0.75, p_a3=0.6, p_h4=0.6, topic=(0.9, 0.5)))
    trials = []
    for rid, data in files.items():
        (d / f"t_{rid}.jsonl").write_bytes(data)
        trials += ["--trials", d / f"t_{rid}.jsonl"]
    (d / "cov.jsonl").write_text("".join(json.dumps({"rater_id": r, "texting_frequency": 1 + i % 7, "ai_familiarity": 1 + (i * 3) % 7}) + "\n"
                                         for i, r in enumerate(files)))
    argv = ["score", *trials, "--key", d / "key.jsonl", "--ratings", d / "ratings.jsonl", "--covariates", d / "cov.jsonl", "--reps", "20"]
    assert quiet(rating_score.main, [*argv, "--report-out", d / "rating_plain.json"])[0] == 0
    assert quiet(rating_score.main, [*argv, "--manifest", frozen, "--expect-sha256", sha, "--report-out", d / "rating.json"])[0] == 0
    assert quiet(rating_score.main, [*argv, "--manifest", frozen, "--expect-sha256", "0" * 64, "--report-out", d / "no.json"])[0] == 2
    assert quiet(rating_score.main, [*argv, "--manifest", frozen, "--report-out", d / "no.json"])[0] == 2
    other = dict(world[4], seed=2)  # a manifest the key was not built from
    (d / "other.json").write_text(json.dumps(other))
    assert quiet(rating_score.main, [*argv, "--manifest", d / "other.json", "--expect-sha256", testset.manifest_hash(other), "--report-out", d / "no.json"])[0] == 2
    assert not (d / "no.json").exists()
    # Amendment 2i item 5: H1 again without the items the export flagged
    mine = [r for r in map(json.loads, key.decode().splitlines()) if r.get("task") == "style" and r["group"] == "grantee" and r["arm"] in ("A0", "A3")]
    ids = sorted({r["item_id"] for r in mine})[:5]
    (d / "flagged.txt").write_text("".join(i + "\n" for i in ids))
    with_manifest = [*argv, "--manifest", frozen, "--expect-sha256", sha]
    flagged = ["--flagged-items", d / "flagged.txt", "--expect-flagged-sha256", hashlib.sha256((d / "flagged.txt").read_bytes()).hexdigest()]
    assert quiet(rating_score.main, [*with_manifest, *flagged, "--report-out", d / "rating_flagged.json"])[0] == 0
    (d / "unknown.txt").write_text("manifest:99999\n")
    unknown = ["--flagged-items", d / "unknown.txt", "--expect-flagged-sha256", hashlib.sha256(b"manifest:99999\n").hexdigest()]
    for bad in (unknown, [*flagged[:3], "0" * 64], flagged[:2]):
        assert quiet(rating_score.main, [*with_manifest, *bad, "--report-out", d / "no.json"])[0] == 2
    assert quiet(rating_score.main, [*argv, *flagged, "--report-out", d / "no.json"])[0] == 2  # no manifest to check the ids against
    assert not (d / "no.json").exists()


def _rating_manifest(d, manifest):
    """The made world's manifest with a style pool per thread: threads 0 to 3 casual_chat, 4 to 7 professional, 8 alone in no_pool."""
    for it in manifest["items"]:
        th = int(it["record_ids"][0].split("-th")[1].split("-")[0]) if it["kind"] == "style_pairwise" else 8
        it["strata"] = {"relationship_class": "work", "channel": "whatsapp", "style_pool": "casual_chat" if th < 4 else "professional" if th < 8 else "no_pool"}
    (d / "rating_frozen.json").write_text(json.dumps(manifest))
    return d / "rating_frozen.json", testset.manifest_hash(manifest)


def _data_counts(d):
    """The freeze through its own CLI, with --counts-out; the other manifests' counts by the same emitter."""
    src, roster, _ = tst._pool_world(d, {"g1": 100, "g2": 20})
    assert quiet(lambda a: testset.main(a) or 0, ["--records", src, "--out", d / "frozen.json", "--seed", "1", "--total", "30", "--floor", "3",
                                                  "--last-month-complete", "--roster", roster, "--counts-out", d / "freeze_counts.json"])[0] == 0
    manifest = json.loads((d / "frozen.json").read_text())
    for name in ("dev", "qa"):
        testset.write_counts(d / f"{name}_counts.json", testset.manifest_counts(manifest, "0" * 64))
    # the data counts through their own CLI: the sources and the freeze guard over this manifest
    months = {"first_month": "2026-01", "last_month": "2026-03", "months": {"2026-01": 1, "2026-03": 1}}
    (d / "coverage.json").write_text(json.dumps({"source_kinds": {"whatsapp": {"parsed": 3, "written": 2, "vault": 1, "dropped_by_consent": 0,
                                                                              "dropped_by_rule": 0} | months}}))
    (d / "ingested.jsonl").write_text('{"source_kind": "whatsapp"}\n' * 2)
    for name, row in (("traces", {"evidence_ids": ["a" * 64]}), ("export", {"id": "b" * 64})):
        (d / name).mkdir()
        (d / name / "rows.jsonl").write_text(json.dumps(row) + "\n")
    sha = hashlib.sha256((d / "frozen.json").read_bytes()).hexdigest()
    assert quiet(data_counts.main, ["--frozen", d / "frozen.json", "--expect-sha256", sha, "--coverage", d / "coverage.json", "--ingested",
                                    d / "ingested.jsonl", "--traces", d / "traces", "--export", d / "export", "--out", d / "data_counts.json"])[0] == 0
    (d / "abstain_manifest.json").write_text(json.dumps({"counts": {"total": 7, "by_kind": {"future_leak": 5, "pre_knowledge": 2}}}))


def _opinions(d):
    (d / "authored.jsonl").write_text("".join(json.dumps({"prompt": f"invented prompt {n}", "answer": "invented"}) + "\n" for n in range(60)))
    assert quiet(opinions.main, ["build", "--authored", d / "authored.jsonl", "--as-of", "2026-01-01T00:00:00+00:00", "--out", d / "om.json",
                                 "--answers-out", d / "oa.jsonl", "--counts-out", d / "opinion_counts.json"])[0] == 0


def _grounding(d):
    """H2a through `s9_grader h2a` (the tests' fake extractor and judge) and H2b through its blind sheet and score."""
    (d / "g").mkdir()
    frozen, sha = tbc.manifest(d / "g", [((c, "whatsapp", "casual_chat"), "aa" * 32, {"item_id": f"i{n}"}) for n, c in enumerate(("work", "work", "partner"))])
    records = tbc.records(d / "g", {"aa" * 32: ["p1", "p2", "p3"]})
    rows = [tg.result(f"i{n}", checks=[tg.check(0, False, "unsupported")], manifest=sha) | {"arm": "A3"} for n in range(3)]
    res = tg.write(d / "res_a3.jsonl", rows)
    with_class = ["--manifest", frozen, "--expect-sha256", sha, "--records", records]
    assert quiet(s9_grader.main, ["h2a", "--results", res, "--extractions-out", d / "e_plain.jsonl", "--report-out", d / "h2a_unchecked.json"],
                 client_factory=tg.FakeClient)[0] in (0, 1)
    # the Owner's check of the judge: one claim the judge called supported is marked unsupported
    assert quiet(h2a.main, ["check-sheet", "--extractions", d / "e_plain.jsonl", "--results", res, "--seed", "1", "--sheet-out", d / "csheet.jsonl",
                            "--key-out", d / "ckey.jsonl"])[0] == 0
    judge = {k["row_id"]: k["judge"] for k in tg.read(d / "ckey.jsonl")}
    missed = min(row for row, v in judge.items() if v == "supported")
    marked = tg.write(d / "cfilled.jsonl", [r | {"verdict": "unsupported" if r["row_id"] == missed else judge[r["row_id"]]} for r in tg.read(d / "csheet.jsonl")])
    check = ["--check-sheet", marked, "--check-key", d / "ckey.jsonl"]
    (d / "e.jsonl").write_bytes((d / "e_plain.jsonl").read_bytes())
    assert quiet(s9_grader.main, ["h2a", "--results", res, "--extractions-out", d / "e.jsonl", "--report-out", d / "h2a_plain.json", *check],
                 client_factory=tg.FakeClient)[0] in (0, 1)
    assert quiet(s9_grader.main, ["h2a", "--results", res, "--extractions-out", d / "e.jsonl", "--report-out", d / "no.json", "--manifest", frozen],
                 client_factory=tg.FakeClient)[0] == 2
    assert quiet(s9_grader.main, ["h2a", "--results", res, "--extractions-out", d / "e.jsonl", "--report-out", d / "h2a.json", *with_class, *check],
                 client_factory=tg.FakeClient)[0] in (0, 1)
    (d / "flagged_h2a.txt").write_text("i0\n")
    flagged = ["--flagged-items", d / "flagged_h2a.txt", "--expect-flagged-sha256", hashlib.sha256(b"i0\n").hexdigest()]
    assert quiet(s9_grader.main, ["h2a", "--results", res, "--extractions-out", d / "e.jsonl", "--report-out", d / "h2a_flagged.json", *with_class, *flagged, *check],
                 client_factory=tg.FakeClient)[0] in (0, 1)
    (d / "unknown.txt").write_text("i7\n")
    for bad in ([*with_class, "--flagged-items", d / "unknown.txt", "--expect-flagged-sha256", hashlib.sha256(b"i7\n").hexdigest()],
                [*with_class, *flagged[:2]], flagged):
        assert quiet(s9_grader.main, ["h2a", "--results", res, "--extractions-out", d / "e.jsonl", "--report-out", d / "no.json", *bad],
                     client_factory=tg.FakeClient)[0] == 2
    live = tg.write(d / "res_a3o.jsonl", [r | {"arm": "A3o"} for r in rows])
    assert quiet(s9_grader.main, ["h2a", "--results", live, "--extractions-out", d / "eo.jsonl", "--report-out", d / "h2a_a3o.json"],
                 client_factory=tg.FakeClient)[0] in (0, 1)
    assert quiet(s9_grader.main, ["h2b-sheet", "--results", res, "--sheet-out", d / "sheet.jsonl", "--key-out", d / "hkey.jsonl"])[0] == 0
    filled = tg.write(d / "filled.jsonl", [r | {"claims": [c | {"confirmed": True} for c in r["claims"]]} for r in tg.read(d / "sheet.jsonl")])
    assert quiet(s9_grader.main, ["h2b-score", "--sheet", filled, "--key", d / "hkey.jsonl", "--report-out", d / "h2b.json"])[0] == 1
    ann = tg.write(d / "ann.jsonl", [{"reply_id": "r1", "human_claims": [{"supported": True}, {"supported": False}],
                                      "instrument_claims": [{"text": "a", "matches": 0}, {"text": "b", "matches": 1}]}])
    judged = tg.write(d / "judged.jsonl", [{"reply_id": "r1", "claims": [{"text": "a", "supported": True}, {"text": "b", "supported": False}]}])
    validate = ["validate", "--jsonl", ann, "--judge-verdicts", judged, "--report-out", d / "validation.json"]
    rc, out = quiet(h2a.main, validate)
    assert rc in (0, 1) and (d / "validation.json").read_text() == out
    assert quiet(h2a.main, validate)[0] == 2  # never overwritten


def _memory(d):
    ans = tm.make_side(d, "answerable", tm.ANSWERABLE, abstain=False)
    ab = tm.make_side(d, "abstain", tm.MUST, abstain=True)
    argv = ["score", "--answerable-sheet", ans["sheet"], "--answerable-key", ans["key"], "--abstain-sheet", ab["sheet"], "--abstain-key", ab["key"],
            *[x for p in ans["results"] for x in ("--answerable-results", p)], *[x for p in ab["results"] for x in ("--abstain-results", p)],
            "--reps", "50", "--report-out", d / "mqa.json"]
    (d / "qa").mkdir(), (d / "ab").mkdir()
    cell = lambda c, i: ((c, "whatsapp", "casual_chat"), f"rec-{i}", {"item_id": i})  # noqa: E731
    qa, qa_sha = tbc.manifest(d / "qa", [cell("work" if i < "q3" else "partner", i) for i in ("q1", "q2", "q3", "q4")])
    abm, ab_sha = tbc.manifest(d / "ab", [cell("work", f"i{n}") for n in range(1, 6)])
    who = tbc.records(d, {f"rec-{i}": [f"c-{i}"] for i in ("q1", "q2", "q3", "q4")} | {f"rec-i{n}": [f"c{n}"] for n in range(1, 6)})
    with_class = ["--qa-manifest", qa, "--expect-qa-sha256", qa_sha, "--abstain-manifest", abm, "--expect-abstain-sha256", ab_sha, "--records", who]
    assert quiet(mqa_score.main, [*argv[:-1], d / "mqa_plain.json"])[0] == 0
    assert quiet(mqa_score.main, [*argv[:-1], d / "no.json", "--qa-manifest", qa, "--expect-qa-sha256", qa_sha])[0] == 2  # no --records
    assert quiet(mqa_score.main, [*argv[:-1], d / "no.json", *with_class[:3], "0" * 64, *with_class[4:]])[0] == 2
    assert quiet(mqa_score.main, [*argv, *with_class])[0] == 0
    other = {"A3": [("mqc:1", "CORRECT", None), ("mqc:2", "ABSTAIN", None)]}
    c = tm.make_side(d, "counter", other, abstain=False)
    assert quiet(mqa_score.main, ["score", "--sample", "counterpart", "--answerable-sheet", c["sheet"], "--answerable-key", c["key"],
                                  "--answerable-results", c["results"][0], "--reps", "50", "--report-out", d / "cqa.json"])[0] == 0
    for name, side in (("mqa", ans), ("abstain", ab)):
        assert quiet(mqa_score.main, ["relabel-sample", "--sheet", side["sheet"], "--sheet-out", d / f"{name}_re.jsonl", "--key-out", d / f"{name}_rk.jsonl"])[0] == 0
        again = [r | {"label": "CORRECT"} | ({"leaked": False} if name == "abstain" else {}) for r in tg.read(d / f"{name}_re.jsonl")]
        tg.write(d / f"{name}_re_filled.jsonl", again)
        assert quiet(mqa_score.main, ["kappa", "--first-sheet", side["sheet"], "--second-sheet", d / f"{name}_re_filled.jsonl",
                                      "--relabel-key", d / f"{name}_rk.jsonl", "--report-out", d / f"{name}_kappa.json"])[0] == 0


def _decisions(d):
    (d / "probes").mkdir()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        _, probe_report, _ = tp._scored(d / "probes", w1_only=6, e3_only=1, both=2, neither=2)
    bank = td._bank()
    main_arms = {"E0": 100, "E1": 105, "E2": 110, "E3": 130, "Cø": 70, "Clen": 90, "W1": 95, "W2": 100, "A0": 80}
    for name, arms in (("main", main_arms), ("b", {"E0": 100, "B1": 135, "B2": 120, "B3": 110})):
        bank.replies = {a: td._arm(bank, n, p=0.6) for a, n in arms.items()}
        (d / name).mkdir()
        f = td._files(d / name, bank)
        reps = [x for a in arms for x in ("--replies", f"{a}={f[a]}")]
        h6 = ["--h6a-baseline", "E0", "--h6a-best", "B1", "--h6-items", "stable"] if name == "b" else []
        assert quiet(dec.main, ["seal", *reps, *h6, "--out", d / f"{name}_seal.json"])[0] == 0
        score = ["score", "--seal", d / f"{name}_seal.json", "--items", f["items"], "--answers", f["answers"], *reps]
        extra = ["--h10a-report", probe_report] if name == "main" else []
        assert quiet(dec.main, [*score, *extra, "--report-out", d / f"decisions_{name}.json"])[0] == 0
        if name == "main":
            (d / name / "flagged.txt").write_text("s000\ns001\n")
            assert quiet(dec.main, [*score, "--drop-flagged", d / name / "flagged.txt", "--report-out", d / "sensitivity.json"])[0] == 0
    return probe_report


def _later(d, probe_dir):
    """The held-out leak audit, the real Decisions and the habit probe, each through its own CLI."""
    (d / "leak").mkdir()
    assert quiet(leak_audit.main, tla._argv(d / "leak"))[0] == 0
    body = json.loads((d / "leak" / "leak_audit.json").read_text())
    body["sha256"]["flagged_ids"] = hashlib.sha256((probe_dir / "flagged.txt").read_bytes()).hexdigest()  # the ids `_decisions` dropped
    (d / "leak_audit.json").write_text(json.dumps(body))

    (d / "real").mkdir()
    log = tr_real.write_jsonl(d / "real" / "log.jsonl", [tr_real.entry(n, chosen=n % 2) for n in range(5)])
    items, answers = d / "real" / "items.jsonl", d / "real" / "answers.jsonl"
    rc, out = quiet(real_decisions.main, ["build", "--log", log, "--elicitation-closed", tr_real.CLOSED.isoformat(), "--items-out", items, "--answers-out", answers])
    assert rc == 0
    made = json.loads(out)
    built = SimpleNamespace(items=items, answers=answers, items_sha256=made["items_sha256"], answers_sha256=made["answers_sha256"])
    done = {r["id"]: r["chosen"] for r in tr_real.read(answers)}
    outs = {"E0": tr_real.run(d / "real", built, "E0", lambda i: f"{done[i.id]}. yes")}
    assert quiet(real_decisions.main, ["seal", "--replies", f"E0={outs['E0']}", "--out", d / "real" / "seal.json"])[0] == 0
    assert quiet(real_decisions.main, tr_real.score_args(built, d / "real" / "seal.json", outs, d / "real_decisions.json"))[0] == 0

    (d / "habit").mkdir()
    rc, out = quiet(habit_probe.main, th.build_argv(th.write_jsonl(d / "habit" / "items.jsonl", [th.item(n) for n in range(9)]), d / "habit" / "run.jsonl"))
    assert rc == 0
    built = SimpleNamespace(items=d / "habit" / "run.jsonl", items_sha256=json.loads(out)["items_sha256"])
    outs = {"E0": th.run(d / "habit", built, "E0", {i: (u if u != "none" else "B") for i, _, u in th.ANSWERS})}
    assert quiet(habit_probe.main, th.seal_args(outs, d / "habit" / "seal.json"))[0] == 0
    answered = th.write_jsonl(d / "habit" / "answers.jsonl", [th.answer(*a) for a in th.ANSWERS])
    assert quiet(habit_probe.main, th.score_args(built, answered, d / "habit" / "seal.json", outs, d / "habit_probe.json"))[0] == 0


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    d = tmp_path_factory.mktemp("reports")
    _rating(d)
    _grounding(d)
    _memory(d)
    _opinions(d)
    probe_report = _decisions(d)
    (d / "audit").mkdir()
    ta.audit(d / "audit")
    _data_counts(d)
    _later(d, d / "main")
    audit = next(p for p in (d / "audit").rglob("report.json"))
    # R is not installed in CI: the shape `mixed_model.R` writes
    (d / "mixed.json").write_text(json.dumps({"trials": 900, "raters": 9, "H1_wald": {"p_one_sided": 0.001, "rejects_at_0.05": True}}))
    (d / "missed.json").write_text(json.dumps({"arm": "A3", "unlisted_facts": h2a_validation.unlisted_facts(
        [{"reply_id": "m1", "human_claims": [{"supported": True}, {"supported": False}], "instrument_claims": [{"supported": True, "matches": 0}]}])}))
    return {"h2a-missed": d / "missed.json", "rating": d / "rating.json", "h2a": d / "h2a.json", "h2a-a3o": d / "h2a_a3o.json", "h2b": d / "h2b.json", "mqa": d / "mqa.json",
            "decisions": d / "decisions_main.json", "decisions-b": d / "decisions_b.json", "decisions-sensitivity": d / "sensitivity.json",
            "probes": probe_report, "audit": audit, "w1-audit": audit, "h2a-validation": d / "validation.json", "mqa-kappa": d / "mqa_kappa.json",
            "abstain-kappa": d / "abstain_kappa.json", "counterpart": d / "cqa.json", "mixed-model": d / "mixed.json",
            "freeze-counts": d / "freeze_counts.json", "dev-counts": d / "dev_counts.json", "qa-counts": d / "qa_counts.json",
            "abstain-manifest": d / "abstain_manifest.json", "data-counts": d / "data_counts.json", "opinion-counts": d / "opinion_counts.json",
            "leak-audit": d / "leak_audit.json", "real-decisions": d / "real_decisions.json", "habit-probe": d / "habit_probe.json"}


def make(tmp_path, paths, name="results.md"):
    out = tmp_path / name
    argv = [x for flag, p in paths.items() for x in (f"--{flag}", str(p))] + ["--out", str(out)]
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        rc = results_tables.main(argv)
    return rc, out.read_text(encoding="utf-8") if out.exists() else None, stderr.getvalue()


def rows(text: str) -> dict[str, list[str]]:
    """The test tables' rows by id."""
    out = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if line.startswith("| H") or cells[0] in ("confidence_AUC", "ranking_mean_rank"):
            if len(cells) == len(results_tables.TEST_HEADER):
                out[cells[0]] = dict(zip(results_tables.TEST_HEADER, cells, strict=True))
    return out


STRATA = ("friend_group", "friend_one_to_one", "professional", "own_writing")
REGISTERED = (*dec.PRIMARY_FAMILY, *dec.SECONDARY_FAMILY, *dec.FAMILY)


def test_every_registered_hypothesis_has_a_row_with_the_scorers_numbers(tmp_path, reports):
    rc, text, err = make(tmp_path, reports)
    assert rc == 0, err
    got = rows(text)
    assert set(REGISTERED) | {f"H4:{s}" for s in STRATA} <= set(got) and "**H3c**" in text
    assert [s for s in re.findall(r"^### (\S+)", text, flags=re.M)] == ["6.1", "6.2", "6.3", "6.4", "6.5", "6.6", "Inputs"]
    assert not {h: r["Estimate"] for h, r in got.items() if r["Verdict"] == "not run"}

    load = lambda flag: json.loads(reports[flag].read_text())  # noqa: E731
    rating, decisions_main = load("rating"), load("decisions")
    assert got["H1"]["p (unadjusted)"] == f"{rating['H1']['p_one_sided']:.4g}" and got["H1"]["n"] == f"{rating['H1']['raters']} raters"
    # the Holm step is the family code's own, over the reports' inputs
    p = {"H1": rating["H1"]["p_one_sided"], "H2a": load("h2a")["h2a"]["p_value"], "H3a": load("mqa")["H3a"]["p_one_sided"],
         "H5": decisions_main["h5_test"]["p_one_sided"]}
    adjusted = rating_score.holm_family(p, "primary")["adjusted"]
    assert {h: got[h]["p (Holm)"] for h in p} == {h: f"{adjusted[h]:.4g}" for h in p}
    assert got["H1"]["Verdict"] == "held" and got["H3a"]["Verdict"].startswith("not held")
    for h in dec.FAMILY:
        assert got[h]["p (Holm)"] == f"{decisions_main['tests'][h]['p_holm']:.4g}"
    assert got["H6a"]["p (unadjusted)"] == f"{load('decisions-b')['secondary_family_input']['H6a']:.4g}"
    for flag, path in reports.items():
        assert f"| --{flag} |" in text and hashlib.sha256(path.read_bytes()).hexdigest() in text


def test_a_missing_report_prints_not_run_and_never_drops_a_row(tmp_path, reports):
    rc, text, _ = make(tmp_path, {}, "none.md")
    assert rc == 0
    got = rows(text)
    assert set(REGISTERED) | {"H4:per stratum"} <= set(got) and all(r["Verdict"] == "not run" for r in got.values())
    assert "no rating report was given (--rating)" in got["H1"]["Estimate"]
    rc, text, _ = make(tmp_path, {**reports, "mqa": tmp_path / "absent.json"}, "partial.md")
    got = rows(text)
    assert rc == 0 and got["H3a"]["Verdict"] == got["H3b"]["Verdict"] == "not run" and "was not found" in got["H3a"]["Estimate"]
    assert got["H1"]["Verdict"] != "not run" and "Not run: the memory-QA report was not found" in text


def test_without_the_rating_report_no_secondary_verdict_is_given(tmp_path, reports):
    rc, text, _ = make(tmp_path, {k: v for k, v in reports.items() if k != "rating"})
    got = rows(text)
    assert rc == 0 and got["H2b"]["Verdict"] == got["H5b"]["Verdict"] == "undecided (no rating report)"
    assert got["H5"]["p (Holm)"] != "not adjusted (no rating report)"


def test_a_scorers_own_not_run_reason_is_printed_and_another_wording_is_withheld(tmp_path, reports):
    bad = json.loads(reports["decisions"].read_text())
    bad["primary_family_not_run"] = {"H5": "no reply file for E0"}
    bad["secondary_family_not_run"] = {"H5b": f"because {SECRET} said so"}
    p = tmp_path / "d.json"
    p.write_text(json.dumps(bad))
    rc, text, _ = make(tmp_path, {**reports, "decisions": p})
    got = rows(text)
    assert rc == 0 and got["H5"]["Estimate"] == "not run: no reply file for E0"
    assert got["H5b"]["Estimate"] == f"not run: {results_tables.WITHHELD}" and SECRET not in text


def test_planted_rater_ids_and_text_never_reach_the_output(tmp_path, reports):
    paths = {}
    for flag, src in reports.items():
        body = json.loads(src.read_text())

        def plant(node):
            if isinstance(node, dict) and node and all(type(v) is int for v in node.values()):
                return
            if isinstance(node, dict):
                for v in list(node.values()):
                    plant(v)
                node.update({"rater_id": SECRET, "text": SECRET, "per_rater": {SECRET: 0.5}, "items": node.get("items", [SECRET]), "note": SECRET,
                             f"{SECRET}-key": {"accuracy": 1.0, "raters": 1}})
            elif isinstance(node, list):
                for v in node:
                    plant(v)

        plant(body)
        paths[flag] = tmp_path / f"{flag}.json"
        paths[flag].write_text(json.dumps(body))
    rc, text, err = make(tmp_path, paths)
    clean = make(tmp_path, reports, "clean.md")[1]
    hashes = lambda t: re.sub(r"[0-9a-f]{64}", "H", t)  # noqa: E731
    assert rc == 0, err
    assert SECRET not in text and hashes(text) == hashes(clean)  # the planted extras are dropped; only the input hashes differ
    assert not re.search(r"\b[gs]\d\b", clean)  # the roster's rater ids


@pytest.mark.parametrize("flag,path", [("rating", ("H1", "raters")), ("h2a", ("h2a", "upper_bound")), ("mqa", ("H3a", "items"))])
def test_text_in_a_scorers_numeric_field_is_refused_and_not_echoed(tmp_path, reports, flag, path):
    body = json.loads(reports[flag].read_text())
    body[path[0]][path[1]] = SECRET
    p = tmp_path / "x.json"
    p.write_text(json.dumps(body))
    rc, text, err = make(tmp_path, {**reports, flag: p})
    assert rc == 2 and text is None and SECRET not in err


def test_h1t_and_the_added_intervals_are_printed_with_the_scorers_numbers(tmp_path, reports):
    text = make(tmp_path, reports)[1]
    got = rows(text)
    load = lambda flag: json.loads(reports[flag].read_text())  # noqa: E731
    rating, main_, b = load("rating"), load("decisions"), load("decisions-b")
    h1t = rating["H1t"]
    assert got["H1t"]["n"] == f"{h1t['raters']} raters" and got["H1t"]["p (unadjusted)"] == f"{h1t['p_one_sided']:.4g}"
    assert f"A0 {h1t['accuracy_A0']:.4f}, A3 {h1t['accuracy_A3']:.4f}" in got["H1t"]["Estimate"] and got["H1t"]["Verdict"] != "not run"
    span = lambda x: f"95% [{x[0]:.4f}, {x[1]:.4f}]"  # noqa: E731
    for h in dec.FAMILY:
        assert got[h]["Interval"] == span(main_["tests"][h]["difference_ci95"])
    for h in ("H6a", "H6b"):
        assert got[h]["Interval"] == span(b["h6_tests"][h]["difference_ci95"])
    assert span(main_["h5b_test"]["vs_majority"]["difference_ci95"]) in got["H5b"]["Interval"]
    for s in STRATA:
        block = rating["H4_own_writing"] if s == "own_writing" else rating["H4"]["strata"][s]
        assert got[f"H4:{s}"]["Interval"] == "Wilson " + span(block["ci95_two_sided"])
    # H3a's interval is read when the memory-QA report holds one
    assert got["H3a"]["Interval"] in (results_tables.NOT_WRITTEN, *([span(load("mqa")["H3a"]["difference_ci95"])] if "difference_ci95" in load("mqa")["H3a"] else []))
    mqa = load("mqa")
    mqa["H3a"]["difference_ci95"] = [0.25, 0.75]
    mqa["A1o"] = {"must_abstain_success": {"k": 3, "n": 4, "estimate": 0.75, "wilson95": [0.3, 0.95], "cluster_bootstrap95": [0.25, 1.0]}}
    p = tmp_path / "mqa.json"
    p.write_text(json.dumps(mqa))
    text = make(tmp_path, {**reports, "mqa": p}, "h3a.md")[1]
    assert rows(text)["H3a"]["Interval"] == "95% [0.2500, 0.7500]"
    assert "| Must-abstain success, A1o (the persona prompt on Claude) | 0.7500 | 3 of 4 | 95% [0.3000, 0.9500] | 95% [0.2500, 1.0000] |" in text


def test_h6a_needs_five_points_and_not_only_a_small_p(tmp_path, reports):
    b = json.loads(reports["decisions-b"].read_text())
    b["secondary_family_input"]["H6a"] = 1e-9
    verdicts = []
    for points in (0.049, 0.05):
        b["h6_tests"]["H6a"] |= {"difference": points, "difference_at_least_5pp": points >= 0.05}
        p = tmp_path / f"b{points}.json"
        p.write_text(json.dumps(b))
        verdicts.append(rows(make(tmp_path, {**reports, "decisions-b": p}, f"h6a{points}.md")[1])["H6a"]["Verdict"])
    assert verdicts == ["not held (significant, below the registered 5 points)", "held"]


def test_the_data_counts_and_the_per_rater_checks_are_aggregates(tmp_path, reports):
    text = make(tmp_path, reports)[1]
    counts = json.loads(reports["freeze-counts"].read_text())
    assert f"| Cutoff T (month) | {counts['t']} |" in text and f"{counts['items']} items: style_pairwise" in text
    g = counts["top_ups_per_grantee"]
    assert f"per Grantee min {g['min']}, median" in text and g["grantees"] == 2 and "7 items: future_leak 5, pre_knowledge 2" in text
    checks_ = json.loads(reports["rating"].read_text())["rater_checks"]
    c = checks_["grantee/style/A3"]
    assert c["raters"] == 9 and c["raters_below_min_trials"] == 0 and 0 <= c["left_share"]["min"] <= c["left_share"]["median"] <= c["left_share"]["max"] <= 1
    assert f"| grantee/style/A3 | 9 | 0 (below 20) | {c['left_share']['min']:.4f} |" in text
    assert "grantee/topic/A3 90" in text  # topic trials rated
    bad = json.loads(reports["freeze-counts"].read_text())
    bad["by_kind_and_stratum"]["style_pairwise"]["friend"] = SECRET
    p = tmp_path / "c.json"
    p.write_text(json.dumps(bad))
    rc, out, err = make(tmp_path, {**reports, "freeze-counts": p}, "bad.md")
    assert rc == 2 and out is None and SECRET not in err


def test_a_holm_level_the_h2a_report_was_not_made_with_is_said(tmp_path, reports):
    assert "rerun it with `--holm-alpha" in make(tmp_path, reports)[1]


def test_the_same_reports_give_the_same_bytes_wherever_they_are(tmp_path, reports):
    moved = {}
    for flag, src in reports.items():
        moved[flag] = tmp_path / f"renamed-{flag}.json"
        moved[flag].write_bytes(src.read_bytes())
    assert make(tmp_path, reports, "a.md")[1] == make(tmp_path, moved, "b.md")[1]
    assert make(tmp_path, reports, "a.md")[0] == 2  # never overwrites


def test_reports_of_the_wrong_arm_or_kind_are_not_read_as_the_registered_ones(tmp_path, reports):
    rc, text, _ = make(tmp_path, {**reports, "h2a": reports["h2a-a3o"]})
    assert rc == 0 and rows(text)["H2a"]["Verdict"] == "not run" and "not of arm A3" in rows(text)["H2a"]["Estimate"]
    rc, text, err = make(tmp_path, {**reports, "decisions": reports["decisions-sensitivity"]}, "s.md")
    assert rc == 2 and "sensitivity" in err


def test_the_probe_scorer_reasons_are_known_wordings():
    for why in ("no labelled absence-probe replies of arm W1 and E3", probes.mqa_score.ScoreError.__name__):
        assert (results_tables.reason(why) == why) is why.startswith("no ")


# --- quantities the plan reports that the tables once left out ----------------------------------------------------------

def _without(tmp_path, reports, flag, *path, name="x.md"):
    """The tables made from `flag`'s report with the key at `path` removed."""
    body = json.loads(reports[flag].read_text())
    node = body
    for k in path[:-1]:
        node = node[k]
    del node[path[-1]]
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(body))
    rc, text, err = make(tmp_path, {**reports, flag: p}, name)
    assert rc == 0, err
    return text


def test_the_recognition_sensitivity_answers_and_lookups_are_printed(tmp_path, reports):
    body = json.loads(reports["rating"].read_text())
    body["H1t_not_recognised_sensitivity"] = body["H1t"] | {"answers": {"A0": {"yes": 1, "no": 2, "unsure": 3, "unanswered": 4},
                                                                     "A3": {"yes": 5, "no": 6, "unsure": 7, "unanswered": 8}}}
    body["rater_lookups"] = {"answered": 14, "looked_up": 2, "unanswered": 1}
    p = tmp_path / "r.json"
    p.write_text(json.dumps(body))
    rc, text, err = make(tmp_path, {**reports, "rating": p})
    assert rc == 0, err
    h = body["H1t"]
    lo, hi = h["ci95_two_sided"]
    assert (f"| H1t sensitivity, topic trials answered No (no family; never replaces H1t) | A0 {h['accuracy_A0']:.4f}; A3 {h['accuracy_A3']:.4f}; "
            f"A0 - A3 {h['mean_difference_A0_minus_A3']:.4f}, 95% [{lo:.4f}, {hi:.4f}]; {h['raters']} raters |") in text
    assert "| A0: yes 1, no 2, unsure 3, unanswered 4; A3: yes 5, no 6, unsure 7, unanswered 8 |" in text
    assert "| Raters who said they looked the study up | 2 of 14 who answered (1 did not answer) |" in text
    body["H1t_not_recognised_sensitivity"] |= {"p_one_sided": None, "raters": 0, "reason": "not run: no topic trial was answered no"}
    p.write_text(json.dumps(body))
    assert "| not run: no topic trial was answered no (0 raters) |" in make(tmp_path, {**reports, "rating": p}, "n.md")[1]


def test_the_sensitivities_without_flagged_items_leave_out_their_trials_and_are_printed(tmp_path, reports):
    d = reports["rating"].parent
    plain, got = (json.loads((d / f).read_text()) for f in ("rating.json", "rating_flagged.json"))
    s = got.pop("H1_without_flagged_items_sensitivity")
    assert got == plain  # nothing else in the report moves
    ids = set((d / "flagged.txt").read_text().split())
    key = [json.loads(x) for x in (d / "key.jsonl").read_text().splitlines()]
    rated = {json.loads(x).get("trial_id") for x in (d / "ratings.jsonl").read_text().splitlines()}
    left = Counter(r["arm"] for r in key if r.get("task") == "style" and r["group"] == "grantee" and r["item_id"] in ids and r["trial_id"] in rated)
    assert s["flagged_items"] == 5 and s["trials_left_out"] == {"A0": left["A0"], "A3": left["A3"]} and left["A0"] + left["A3"]
    d2 = reports["h2a"].parent
    plain2, got2 = (json.loads((d2 / f).read_text()) for f in ("h2a.json", "h2a_flagged.json"))
    s2 = got2["h2a_without_flagged_items_sensitivity"]
    assert got2["h2a"] == plain2["h2a"] and s2["replies_left_out"] == 1 and s2["sample"]["claims"] == plain2["h2a"]["sample"]["claims"] - 2
    assert not any("family" in k for k in s2)
    rc, text, err = make(tmp_path, {**reports, "rating": d / "rating_flagged.json", "h2a": d2 / "h2a_flagged.json"})
    assert rc == 0, err
    assert (f"| H1 sensitivity, without flagged test items (no family; never replaces H1) | A0 {s['accuracy_A0']:.4f}; A3 {s['accuracy_A3']:.4f}; ") in text
    assert f"5 items flagged, trials left out: A0 {left['A0']}, A3 {left['A3']} |" in text
    assert (f"| H2a sensitivity, without flagged test items (no family; never replaces H2a) | rate {s2['sample']['rate']:.4f}, "
            f"95% upper bound {s2['upper_bound']:.4f}, {s2['sample']['claims']} claims; 1 items flagged, 1 replies left out |") in text
    rc, text, err = make(tmp_path, reports, "without.md")
    assert "never replaces H1) | not run: the rating report was made without --flagged-items |" in text
    assert "never replaces H2a) | not run: the H2a report was made without --flagged-items |" in text


def test_a_rating_report_without_the_2g_keys_says_so(tmp_path, reports):
    text = _without(tmp_path, reports, "rating", "H1t_not_recognised_sensitivity", name="a.md")
    assert f"(no family; never replaces H1t) | {results_tables.NOT_WRITTEN} |" in text and f"answers by arm | {results_tables.NOT_WRITTEN} |" in text
    assert "looked the study up | 0 of 0 who answered (15 did not answer) |" in text  # the fixture's covariates hold no closing answer
    body = json.loads(reports["rating"].read_text())
    body.pop("rater_lookups", None)
    p = tmp_path / "b.json"
    p.write_text(json.dumps(body))
    assert "looked the study up | not run: the rating report was made without the covariate answers |" in make(tmp_path, {**reports, "rating": p}, "b.md")[1]


def test_the_decision_arm_table_has_the_repeated_sentence_share(tmp_path, reports):
    body = json.loads(reports["decisions"].read_text())
    body["arms"]["E0"]["repetition_share"] = 0.125
    body["arms"]["E1"].pop("repetition_share", None)
    p = tmp_path / "d.json"
    p.write_text(json.dumps(body))
    text = make(tmp_path, {**reports, "decisions": p})[1]
    head = next(x for x in text.splitlines() if x.startswith("| Arm | Stable |")).strip("|").split("|")
    at = [c.strip() for c in head].index("Repeats a sentence")
    cell = lambda a: next(x for x in text.splitlines() if x.startswith(f"| {a} |") and x.count("|") == len(head) + 1).strip("|").split("|")[at].strip()  # noqa: E731
    assert cell("E0") == "0.1250" and cell("E1") == "-"


def test_the_opinion_item_count_and_raters_by_group(tmp_path, reports):
    text = make(tmp_path, reports)[1]
    by = json.loads(reports["rating"].read_text())["raters_by_group"]
    assert by["grantee"] == {"in_key": 9, "with_ratings": 9} and by["stranger"] == {"in_key": 6, "with_ratings": 6}
    assert "| Raters by group (in the key; with ratings) | Grantees 9; 9; strangers 6; 6 |" in text and "| Raters in the key; with ratings | 15; 15 |" in text
    assert "| Opinion items (sealed prompts) | 60 |" in text
    old = _without(tmp_path, reports, "rating", "raters_by_group", name="old.md")
    assert f"| Raters by group (in the key; with ratings) | {results_tables.NOT_WRITTEN} |" in old
    none = make(tmp_path, {k: v for k, v in reports.items() if k != "opinion-counts"}, "none.md")[1]
    assert "| Opinion items (sealed prompts) | not run: no opinion prompt counts was given (--opinion-counts) |" in none


def test_the_claim_target_and_achieved_power_are_printed(tmp_path, reports):
    text = make(tmp_path, reports)[1]
    got = json.loads(reports["h2a"].read_text())["h2a"]["achieved_power"]
    two = got["power"]["0.02"]
    assert f"| H2a claims against the registered target | {got['claims']} claims; target 700 not met |" in text
    assert f"| H2a achieved power, assumed true rate 2% | {two['0.05']:.4f} at alpha 0.05, {two['0.0125']:.4f} at alpha 0.0125 (effective n {got['n']}, rounded down) |" in text
    assert "| H2a achieved power, assumed true rate 3% |" in text
    assert f"| H2a achieved power, assumed true rate 2% | {results_tables.NOT_WRITTEN} |" in _without(tmp_path, reports, "h2a", "h2a", "achieved_power", name="old.md")
    none = make(tmp_path, {k: v for k, v in reports.items() if k != "h2a"}, "none.md")[1]
    assert "| H2a claims against the registered target | not run: no H2a report was given (--h2a) |" in none


# --- the breakdowns by relationship class and style pool ---------------------------------------------------------------

def test_the_registered_figures_are_the_same_with_and_without_the_breakdowns(tmp_path, reports):
    plain = {}
    for flag in ("rating", "h2a", "mqa"):
        plain[flag] = reports[flag].with_name(f"{flag}_plain.json")
        a, b = (json.loads(p.read_text()) for p in (plain[flag], reports[flag]))
        extra = {k for k in b if k.endswith("_descriptive") and k.startswith("by_")}
        assert extra and {k: v for k, v in b.items() if k not in extra} == {k: v for k, v in a.items() if k != "by_relationship_class_descriptive"}
    with_, without = make(tmp_path, reports, "a.md")[1], make(tmp_path, {**reports, **plain}, "b.md")[1]
    assert rows(with_) == rows(without)
    cut = lambda t: re.sub(r"[0-9a-f]{64}", "H", re.sub(r"\*\*By relationship class.*?(?=\*\*The frozen-set)", "", t, flags=re.S))  # noqa: E731
    assert cut(with_) == cut(without)


def test_the_breakdowns_print_the_scorers_figures_and_no_figure_for_a_small_cell(tmp_path, reports):
    text = make(tmp_path, reports)[1]
    load = lambda flag: json.loads(reports[flag].read_text())  # noqa: E731
    span = lambda x: f"95% [{x[0]:.4f}, {x[1]:.4f}]"  # noqa: E731
    rating = load("rating")
    c = rating["by_relationship_class_descriptive"]["H1"]["cells"]["professional"]
    assert f"| H1, H1b: share detected (Grantees) | professional | A3 | {c['A3']['estimate']:.4f} | {span(c['A3']['ci95'])} | {c['raters']} raters |" in text
    pools = rating["by_style_pool_descriptive"]["H4"]["cells"]
    c = pools["professional"]
    assert c["raters"] == 4 and (f"| H4: preferred in pairs | professional | A3 over A2 | share for A3 {c['share_A3']:.4f} | Wilson {span(c['ci95'])} | "
                                 f"{c['pairs']} pairs, 4 raters |") in text
    assert pools["no_pool"] == {"withheld": "below"} and pools["casual_chat"] == {"withheld": "complement"}
    assert "| H4: preferred in pairs | no_pool | - | not shown: below 3 raters | - | - |" in text
    assert "not shown: a cell below 3 raters could be got by subtraction" in text
    b = load("h2a")["by_relationship_class_descriptive"]
    assert b["cells"]["partner"] == {"replies_graded": 1, "claims": 2, "replies_with_claims": 1, "events": 1, "rate": 0.5,
                                     "upper_bound_one_sided_95": b["cells"]["partner"]["upper_bound_one_sided_95"]}  # 3 Counterparts
    assert b["cells"]["work"]["claims"] == 4 and b["cells"]["work"]["rate"] == 0.5
    assert "| H2a: ungrounded-fact rate | work | A3 | rate 0.5000 (2 ungrounded) |" in text
    # the answerable sheet's two classes hold two Counterparts each; the must-abstain sheet's one holds five
    assert "| H3b, H3c: answerable accuracy | partner | - | not shown: below 3 Counterparts | - | - |" in text
    w = load("mqa")["by_relationship_class_descriptive"]["must_abstain"]["cells"]["work"]["arms"]["A3"]
    assert (w["k"], w["n"]) == (4, 5) and "| H3a, H3c: must-abstain success | work | A3 | 0.8000 |" in text and "| 4 of 5 |" in text
    assert "**Per-pool style results** (exploratory" in text and "**The frozen-set retrieval comparison:** not an input here" in text
    assert f"**The third-party training run:** {results_tables.NOT_WRITTEN}." in text and "Distortion, the" not in text


def test_a_report_without_the_breakdown_or_no_report_says_why(tmp_path, reports):
    plain = {flag: reports[flag].with_name(f"{flag}_plain.json") for flag in ("h2a", "mqa")}
    rc, text, err = make(tmp_path, {**reports, **plain})
    assert rc == 0, err
    assert "| H2a: ungrounded-fact rate | - | - | not run: the H2a report was made without --manifest and --records | - | - |" in text
    assert "not run: the memory-QA report was made without --qa-manifest and --records" in text
    none = make(tmp_path, {}, "none.md")[1]
    assert "| H4: preferred in pairs | - | - | not run: no rating report was given (--rating) | - | - |" in none


@pytest.mark.parametrize("key,name", [("by_relationship_class_descriptive", f"{SECRET} x"), ("by_style_pool_descriptive", "family")])
def test_a_cell_name_off_the_list_is_refused_and_not_echoed(tmp_path, reports, key, name):
    body = json.loads(reports["rating"].read_text())
    block = body[key]["H1"]
    block["names"], block["cells"] = [name], {name: {"withheld": "below"}}
    p = tmp_path / "r.json"
    p.write_text(json.dumps(body))
    rc, text, err = make(tmp_path, {**reports, "rating": p})
    assert rc == 2 and text is None and name not in err


# --- the leak audit, real Decisions, habit probe and distortion ------------------------------------------------------------

def _edited(tmp_path, reports, flag, change, name="e"):
    """The made report of `flag` with `change` applied to it, as a new file."""
    body = json.loads(reports[flag].read_text())
    change(body)
    p = tmp_path / f"{name}-{flag}.json"
    p.write_text(json.dumps(body))
    return p


def test_the_leak_audit_is_printed_and_must_match_the_sensitivity_run(tmp_path, reports):
    text = make(tmp_path, reports)[1]
    assert ("Held-out leak audit (Amendment 1g, item 11): 3 of 5 held-out vignettes flagged; by source: exemplar 1, interview 1, questionnaire 1 "
            "(one vignette can be flagged by more than one).") in text
    other = _edited(tmp_path, reports, "leak-audit", lambda b: b["sha256"].update(flagged_ids="0" * 64))
    rc, text, err = make(tmp_path, {**reports, "leak-audit": other}, "o.md")
    assert rc == 2 and text is None and "flagged_ids sha256 differs" in err
    none = _edited(tmp_path, reports, "leak-audit", lambda b: b.update(flagged_items=0, flagged_by_source=dict.fromkeys(b["flagged_by_source"], 0)), "z")
    text = make(tmp_path, {**{k: v for k, v in reports.items() if k != "decisions-sensitivity"}, "leak-audit": none}, "z.md")[1]
    assert "0 of 5 held-out vignettes flagged" in text and "Sensitivity run without flagged items: there is none, because no item was flagged." in text
    text = make(tmp_path, {k: v for k, v in reports.items() if k != "leak-audit"}, "m.md")[1]
    assert "Held-out leak audit: not run: no held-out leak audit report was given (--leak-audit)." in text


def test_the_real_decisions_and_the_habit_probe_are_printed_as_descriptive(tmp_path, reports):
    text = make(tmp_path, reports)[1]
    r = json.loads(reports["real-decisions"].read_text())["arms"]["E0"]
    span = lambda x: f"95% [{x[0]:.4f}, {x[1]:.4f}]"  # noqa: E731
    assert "**Real Decisions logged after E** (descriptive" in text and f"| E0 | 5 of 5 | 1.0000 | {span(r['wilson95'])} | 1.0000 |" in text
    h = json.loads(reports["habit-probe"].read_text())
    o, a = h["owner"]["chose_usual"], h["arms"]["E0"]
    assert ("6 situations answered, 3 unanswered. The Owner: departures 3, same as usual 2, no usual 1; picked the usual "
            f"2 of 5; 0.4000; {span(o['wilson95'])}.") in text
    cell = lambda x: f"{x.get('agreed', x.get('picked'))} of {x['n']}; {x['share']:.4f}; {span(x['wilson95'])}"  # noqa: E731
    assert f"| E0 | {cell(a['all'])} | {cell(a['departure'])} | {cell(a['same_as_usual'])} | {cell(a['picked_usual'])} | 1.0000 |" in text
    empty = _edited(tmp_path, reports, "real-decisions", lambda b: b.update(n=0, arms={}))
    unanswered = _edited(tmp_path, reports, "habit-probe", lambda b: b.update(n=0, unanswered=9))
    text = make(tmp_path, {**reports, "real-decisions": empty, "habit-probe": unanswered}, "0.md")[1]
    assert "None: no real Decision was logged after E (n = 0)." in text and "| Arm | Agreed |" not in text
    assert "None: no situation was answered (9 unanswered, n = 0)." in text
    none = make(tmp_path, {}, "none.md")[1]
    assert "Not run: no real-Decisions report was given (--real-decisions)." in none and "Not run: no habit-probe report was given (--habit-probe)." in none
    rc, text, err = make(tmp_path, {**reports, "habit-probe": reports["real-decisions"]}, "w.md")
    assert rc == 2 and text is None and "not a report of the habit_probe set" in err


def test_distortion_is_printed_beside_the_owners_figures_or_says_why_not(tmp_path, reports):
    def add(b):
        b["arms"]["E0"] |= {"riskier_share": 0.25, "self_agreement": {"items": 7, "mean": 0.8}}
        b["arms"]["E1"].pop("riskier_share", None), b["arms"]["E1"].pop("self_agreement", None)
        b |= {"owner_riskier_share": 0.375, "owner_retest_agreement": 0.875}

    text = make(tmp_path, {**reports, "decisions": _edited(tmp_path, reports, "decisions", add)})[1]
    assert "| E0 | 0.2500 | 0.3750 | 0.8000 | 7 | 0.8750 |" in text
    assert "| E1 | not run: no item names a riskier option | - | not run: no reply has samples | - | - |" in text

    def strip(b):
        for e in b["arms"].values():
            e.pop("riskier_share", None), e.pop("self_agreement", None)

    paths = {**reports, "decisions": _edited(tmp_path, reports, "decisions", strip, "s"), "decisions-b": _edited(tmp_path, reports, "decisions-b", strip, "s")}
    assert "Not run: the decision report holds no riskier share" in make(tmp_path, paths, "s.md")[1]
    assert "**Distortion** (descriptive" in make(tmp_path, {}, "n.md")[1]


# --- leak flags, the dev set's mix and small H4 strata ------------------------------------------------------------------------

def test_leak_flag_rates_are_printed_by_chats_kind_and_outcome(tmp_path, reports):
    assert "Not run: the data counts report was made without the leak flags inputs." in make(tmp_path, reports)[1].replace("not run:", "Not run:")
    rows_ = [("g1", [("name", "refused")]), ("g2", []), ("g3", [(SECRET, "allowed")]), ("g3", []), (None, [("name", "regenerated")]), (None, [])]
    got = data_counts.leak_flag_counts(rows_)
    p = _edited(tmp_path, reports, "data-counts", lambda b: b.update(leak_flags=got))
    text = make(tmp_path, {**reports, "data-counts": p}, "f.md")[1]
    lo, hi = got["grantee"]["kinds"]["name"]["refused"]["ci95"]
    assert f"| Grantees' chats | name | refused | 1 | 1 of 4 | 0.2500 | 95% [{lo:.4f}, {hi:.4f}] |" in text
    assert "| Owner's chats | name | regenerated | 1 | 1 of 2 | 0.5000 |" in text and "| Owner's chats | vault |" not in text
    assert "ignores clustering by person. Grantees' chats: unknown_flags 1; Owner's chats: unknown_flags 0." in text and SECRET not in text
    p = _edited(tmp_path, reports, "data-counts", lambda b: b.update(leak_flags=data_counts.leak_flag_counts(rows_[:2])), "two")
    assert "| Grantees' chats | - | - | not shown: turns from fewer than 3 Grantees | - | - | - |" in make(tmp_path, {**reports, "data-counts": p}, "g.md")[1]


def test_the_dev_mix_is_printed_beside_the_frozen_mix_when_the_counts_hold_it(tmp_path, reports):
    assert "Not run: the development-set counts hold no strata_mix." in make(tmp_path, reports)[1]
    mix = devset.strata_mix([{"strata": {"relationship_class": c}} for c in ("work", "work", "friend_group")], {"work": 3, "?": 1})
    p = _edited(tmp_path, reports, "dev-counts", lambda b: b.update(strata_mix=mix))
    text = make(tmp_path, {**reports, "dev-counts": p}, "m.md")[1]
    assert "| unknown | 0 | 1 |" in text and "| work | 2 | 3 |" in text and "| friend_group | 1 | 0 |" in text
    assert f"Total variation distance between the two mixes: {mix['tvd_relationship_class']:.4f}." in text
    assert "Not run: no development-set counts was given (--dev-counts)." in make(tmp_path, {}, "n.md")[1]


def test_an_h4_stratum_with_fewer_than_three_raters_shows_the_verdict_only(tmp_path, reports):
    clean = rows(make(tmp_path, reports)[1])

    def shrink(b):
        b["H4"]["strata"]["professional"] |= {"raters": 2, "pairs": 17, "share_A3": 0.987654}
        b["H4_own_writing"] |= {"raters": 1, "pairs": 19}

    rc, text, err = make(tmp_path, {**reports, "rating": _edited(tmp_path, reports, "rating", shrink)}, "h.md")
    assert rc == 0, err
    got = rows(text)
    hidden = "not shown: below 3 raters"
    for h in ("H4:professional", "H4:own_writing"):
        r = got[h]
        assert (r["Estimate"], r["Interval"], r["n"], r["p (unadjusted)"], r["p (Holm)"]) == (hidden, hidden, hidden, "-", "-")
        assert r["Verdict"] in ("held (Holm rejects)", "not held (Holm does not reject)")
        assert r["Verdict"].startswith("held") is clean[h]["Verdict"].startswith("held")
    assert f"professional {hidden}" in text and "professional 17" not in text and "0.9877" not in text.split("**By relationship class")[0]
    # the family and the Holm step are unchanged
    assert {h: r["p (Holm)"] for h, r in got.items() if h not in ("H4:professional", "H4:own_writing")} == \
        {h: r["p (Holm)"] for h, r in clean.items() if h not in ("H4:professional", "H4:own_writing")}
    assert re.findall(r"Holm over m = .*", text) == re.findall(r"Holm over m = .*", make(tmp_path, reports, "c.md")[1])


# --- H2a by the Owner's route ------------------------------------------------------------------------------------------------

def _owner_route(tmp_path, recheck=True):
    sheet = [SimpleNamespace(reply_id=f"r{n}") for n in range(5)]
    marked = [{"reply_id": i.reply_id, "human_claims": [{"supported": True, "second": True}, {"supported": False, "second": True}]} for i in sheet]
    got = h2a_sample.fallback_report(sheet, marked, recheck=sheet if recheck else None, holm_alpha=0.0125)
    (tmp_path / "h2a_owner.json").write_text(json.dumps(got))
    failed = h2a_validation.validation_report([{"reply_id": "v1", "human_claims": [{"supported": True}], "instrument_claims": []}])
    (tmp_path / "failed.json").write_text(json.dumps(failed))
    return tmp_path / "h2a_owner.json", tmp_path / "failed.json", got


def test_the_owner_marked_h2a_is_read_and_said(tmp_path, reports):
    h2a_path, failed, got = _owner_route(tmp_path)
    rc, text, err = make(tmp_path, {**reports, "h2a": h2a_path, "h2a-validation": failed})
    assert rc == 0, err
    r = rows(text)["H2a"]
    assert r["Estimate"] == "rate 0.5000 (5 ungrounded)" and r["n"] == "10 claims in 5 replies" and r["Verdict"] != "not run"
    assert "H2a: the 5 replies were marked by the Owner, not by the instrument, because the instrument failed its gate." in text
    assert "10 claims, 5 replies with claims, 5 replies marked by the Owner |" in text
    assert "| H2a claims against the registered target | 10 claims; target 700 not met |" in text and "| H2a achieved power, assumed true rate 2% |" in text
    assert "not run: the Owner-marked H2a report holds no breakdown" in text
    assert f"| Frozen manifest sha256 | {json.loads(reports['freeze-counts'].read_text())['manifest_sha256']} |" in text
    again = got["recheck"]
    assert "| The Owner's second pass over the replies H2a is scored on | Result |" in text and f"| Claims in both passes | {again['claims_in_both']} |" in text
    assert "The Owner's second pass over the validation sample: not run: the Owner's second pass is not in the report." in text
    assert "two people" not in text and "adjudicated" not in text
    h2a_path, failed, _ = _owner_route(tmp_path, recheck=False)
    text = make(tmp_path, {**reports, "h2a": h2a_path, "h2a-validation": failed}, "n.md")[1]
    assert "The Owner's second pass over the replies H2a is scored on: not run: the Owner's second pass is not in the report." in text


def test_the_validation_report_prints_the_recheck(tmp_path, reports):
    marked = [{"reply_id": "v1", "human_claims": [{"supported": True, "second": True}, {"supported": False, "second": False}, {"supported": True}],
               "second_only": 2, "instrument_claims": [{"supported": True, "matches": 0}, {"supported": False, "matches": 1}]}]
    got = h2a_validation.validation_report(marked, ["v1"])
    (tmp_path / "v.json").write_text(json.dumps(got))
    assert got["h2a_scoring_route"] == "owner"  # recall 2 of 3
    h2a_path = _owner_route(tmp_path)[0]
    text = make(tmp_path, {**reports, "h2a": h2a_path, "h2a-validation": tmp_path / "v.json"})[1]
    for line in ("| Replies, claims the Owner marked | 1, 3 |", "| Claims in the first pass only | 1 |", "| Claims in the second pass only | 2 |",
                 f"| Alpha between the Owner's two passes | {got['recheck']['alpha']:.4f} |"):
        assert line in text


def test_the_missed_facts_and_the_trials_counted_as_spotted_are_printed(tmp_path, reports):
    text = make(tmp_path, reports)[1]
    line = next(x for x in text.splitlines() if x.startswith("| test replies (A3) |"))
    assert "| 1 of 2; 0.5000;" in line and "| 1 of 1; 1.0000;" in line and "| 0 of 1; 0.0000;" in line
    assert "No reply gave itself away." in text
    away = _edited(tmp_path, reports, "rating", lambda b: b.update(given_away_trials={"grantee/style/A3": 4}))
    assert "| grantee/style/A3 | 4 |" in make(tmp_path, {**reports, "rating": away}, "away.md")[1]
    left = {k: v for k, v in reports.items() if k != "h2a-missed"}
    assert "| test replies (A3) | not run:" in make(tmp_path, left, "left.md")[1]


def test_a_route_the_validation_contradicts_is_refused(tmp_path, reports):
    h2a_path, failed, _ = _owner_route(tmp_path)
    for paths in ({**reports, "h2a": h2a_path}, {**reports, "h2a-validation": failed}):
        rc, text, err = make(tmp_path, paths)
        assert rc == 2 and text is None and "h2a_scoring_route" in err
    bad = _edited(tmp_path, {"h2a": h2a_path}, "h2a", lambda b: b.update(route=SECRET))
    rc, text, err = make(tmp_path, {**reports, "h2a": bad})
    assert rc == 2 and text is None and SECRET not in err


def test_h2a_prints_both_bounds_and_the_checks_shares(tmp_path, reports):
    r = json.loads(reports["h2a"].read_text())["h2a"]
    c = r["judge_check"]
    assert r["p_value_corrected"] > r["p_value_registered"] and r["p_value"] == r["p_value_corrected"]
    text = make(tmp_path, reports)[1]
    got = rows(text)["H2a"]
    assert f"95% one-sided upper bound {r['upper_bound']:.4f}" in got["Interval"] and f"with the judge's check {c['upper_bound']:.4f}" in got["Interval"]
    assert f"with the judge's check {c['sample']['rate']:.4f}" in got["Estimate"]
    assert "**H2a's judge, checked on the replies it scored** (Amendment 2k, item 4)." in text
    assert "| Claims the judge called supported; checked by the Owner | 3; 3 |" in text
    assert "| The judge's miss rate (checked supported claims the Owner marks unsupported) | 1 of 3;" in text
    none = make(tmp_path, {**reports, "h2a": reports["h2a"].with_name("h2a_unchecked.json")}, "unchecked.md")[1]
    assert rows(none)["H2a"]["Verdict"] == "not run" and "the judge's check is missing" in rows(none)["H2a"]["Estimate"]
    assert "Not run: the H2a report was made without the check" in none


def test_the_remembering_runs_the_h1_rule_and_the_text_differences_are_printed(tmp_path, reports):
    """Amendment 2k item 5. The fixture's rating report was made without an answer on remembering, so the keys are planted."""
    body = json.loads(reports["rating"].read_text())
    body["rater_remembered"] = {"never": 4, "few": 2, "half": 1, "most": 1, "unanswered": 1}
    body["H1_without_remembering_raters"] = body["H1"] | {"raters": 7}
    body["H1b_without_remembering_raters"] = body["H1b"] | {"n": 2}
    share = {"count": 1.5, "share": 0.5, "ci95": [0.1, 0.9]}
    cell = {"trials": 3, "raters": 3, "texts_taken_out": 2, "real_longer": share, "different_scripts": share}
    body["real_against_reply_descriptive"] = {"A0": cell, "A3": cell | {"raters": 2}}
    p = tmp_path / "r.json"
    p.write_text(json.dumps(body))
    rc, text, err = make(tmp_path, {**reports, "rating": p})
    assert rc == 0, err
    h = body["H1_without_remembering_raters"]
    assert "how often they remembered the real reply | never 4, a few times 2, about half the time 1, most of the time 1, no answer 1 |" in text
    assert f"never replaces H1) | A0 {h['accuracy_A0']:.4f}, A3 {h['accuracy_A3']:.4f}, A0 - A3 " in text and "; 7 raters |" in text
    assert "never replaces H1b) | not shown: below 3 raters |" in text
    assert "| A0 | 0.5000 (1.5000 of 3), Wilson 95% [0.1000, 0.9000] | 0.5000 (1.5000 of 3), Wilson 95% [0.1000, 0.9000] | 3 raters | 2 |" in text
    assert "| A3 | not shown: below 3 raters | not shown: below 3 raters | not shown: below 3 raters | 2 |" in text
    assert "H1 needs at least" not in text
    # fewer than 5 Grantees: p = 1 with the rule under the primary table, and with fewer than 3 no figure of theirs
    rule = "H1 needs at least 5 Grantees with 20 completed trials in both A0 and A3, and this run has 2: p = 1"
    body["H1"] |= {"raters": 2, "p_one_sided": 1.0, "rule": rule}
    body["primary_family_input"] = {"H1": 1.0}
    p.write_text(json.dumps(body))
    text = make(tmp_path, {**reports, "rating": p}, "few.md")[1]
    assert f"{rule}.\n" in text and rows(text)["H1"]["p (unadjusted)"] == "1"
    assert rows(text)["H1"]["Estimate"] == "not shown: below 3 raters" and rows(text)["H1"]["Verdict"] == "not held"
    # a report made without the covariate answers says so
    del body["rater_remembered"]
    p.write_text(json.dumps(body))
    assert "never replaces H1b) | not run: the rating report was made without the covariate answers |" in make(tmp_path, {**reports, "rating": p}, "without.md")[1]
