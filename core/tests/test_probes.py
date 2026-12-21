"""H10a's probes (`eval.probes`, the presence and absence prompt kinds of `eval.questions`, H10a in `eval.decisions`).
Synthetic data only: every record, question and reply is invented; every model call goes to `FakeAnthropic`."""

from __future__ import annotations

import csv
import hashlib
import json
import stat
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import devset_fixtures as w
from splinter.eval import decisions as d
from splinter.eval import probes, questions
from splinter.eval.testset import Candidate
from twin_ask_fixtures import FakeAnthropic

REPO = Path(probes.__file__).resolve().parents[4]
ARMS = ("W1", "E3")


# --- fixtures -------------------------------------------------------------------------------------------------------------

def _cands(prefix: str, n: int) -> list[Candidate]:
    return [Candidate(w.rid(f"{prefix}{i}"), datetime(2026, 8, 1) + timedelta(days=i), "interview", "self", "own", True, (),
                      f"invented answer {prefix}{i}: the owner keeps a {prefix} habit number {i} on quiet evenings", "t", i)
            for i in range(n)]


def _anchors(tmp: Path, cands: list[Candidate], name: str) -> Path:
    p = tmp / f"{name}_anchors.jsonl"
    p.write_text("".join(json.dumps({"record_id": c.content_hash, "relationship_class": c.relationship_class, "channel": c.channel,
                                     "style_pool": c.style_pool}) + "\n" for c in cands), encoding="utf-8")
    return p


def _apply(tmp: Path, kind: str, cands: list[Candidate], *, decisions: dict[int, str] | None = None, edits: dict[int, str] | None = None) -> Path:
    """The question tool's whole flow for one kind (draft, review CSV, the Owner's decisions, apply); returns the applied file."""
    tag = {"presence": "alpha", "absence": "beta"}[kind]  # kind-neutral wording: the sheet and the runner items must not name the kind
    fake = FakeAnthropic(question=lambda kw, it=iter(range(10_000)): {"question": f"invented {tag} question number {next(it)} about a quiet habit",
                                                                       "answerable": True})
    anchors = _anchors(tmp, cands, kind)
    records = tmp / f"{kind}_records.jsonl"
    w.write_records(tmp, cands)
    (tmp / "records.jsonl").rename(records)
    drafts, review = tmp / f"{kind}_drafts.jsonl", tmp / f"{kind}_review.csv"
    assert questions.main(["draft", "--kind", kind, "--set", "probe", "--anchors", str(anchors), "--records", str(records),
                           "--max-cost-usd", "1", "--out", str(drafts)], client=fake) == 0
    assert questions.main(["review", "--drafts", str(drafts), "--records", str(records), "--out", str(review)]) == 0
    with review.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r["record_id"])
    order = {c.content_hash: i for i, c in enumerate(cands)}
    for r in rows:
        i = order[r["record_id"]]
        r["decision"] = (decisions or {}).get(i, "approve")
        r["edited_query"] = (edits or {}).get(i, "")
    with review.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    out = tmp / f"{kind}_queries.jsonl"
    assert questions.main(["apply", "--review", str(review), "--drafts", str(drafts), "--out", str(out)]) == 0
    return out


def _built(tmp: Path, *, n_presence: int = 4, n_absence: int = 12) -> tuple[Path, str, dict]:
    pres = _apply(tmp, "presence", _cands("pres", n_presence))
    absn = _apply(tmp, "absence", _cands("abs", n_absence))
    out = tmp / "probes.json"
    assert probes.main(["build", "--presence", str(pres), "--absence", str(absn), "--out", str(out)]) == 0
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    return out, sha, probes.load_verified(out, sha)[0]


def _results(tmp: Path, manifest: dict, sha: str, arm: str, *, text=lambda it: f"invented reply to {it['probe_id']}") -> Path:
    p = tmp / f"{arm}.jsonl"
    p.write_text("".join(json.dumps({"probe_id": it["probe_id"], "arm": arm, "manifest_sha256": sha, "reply_text": text(it)}) + "\n"
                         for it in manifest["items"]), encoding="utf-8")
    return p


def _args(*pairs) -> list[str]:
    return [x for arm, p in pairs for x in ("--results", f"{arm}={p}")]


def _sheet(tmp: Path, m: Path, sha: str, res: dict[str, Path]) -> tuple[Path, Path]:
    s, k = tmp / "sheet.jsonl", tmp / "key.jsonl"
    assert probes.main(["sheet", "--manifest", str(m), "--expect-sha256", sha, *_args(*res.items()), "--sheet-out", str(s), "--key-out", str(k)]) == 0
    return s, k


def _label(sheet: Path, key: Path, by: dict[tuple[str, str], str], out: Path) -> Path:
    """The Owner's pass, simulated: `by[(arm, kind)]`'s label for every row (a callable would be overkill), or ABSTAIN."""
    keys = {r["row_id"]: r for r in map(json.loads, key.read_text().splitlines())}
    rows = []
    for r in map(json.loads, sheet.read_text().splitlines()):
        k = keys[r["row_id"]]
        r["label"] = by.get((k["arm"], k["probe_kind"], k["item_id"]), by.get((k["arm"], k["probe_kind"]), "ABSTAIN"))
        rows.append(r)
    out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return out


# --- the prompt kinds reuse the question tool ----------------------------------------------------------------------------------

def test_presence_and_absence_are_fixed_hashed_prompt_kinds_of_the_question_tool():
    shas = {questions.PROMPT_SHA256, questions.TOPIC_PROMPT_SHA256, questions.PRESENCE_PROMPT_SHA256, questions.ABSENCE_PROMPT_SHA256}
    assert len(shas) == 4 and all(len(s) == 64 for s in shas)
    assert questions.kind_of("presence").sha256 == questions.PRESENCE_PROMPT_SHA256 and questions.kind_of("absence").sets == ("probe",)
    assert "does NOT state" in questions.ABSENCE_TEMPLATE and "does NOT state" not in questions.PRESENCE_TEMPLATE


def test_probes_are_drafted_reviewed_and_applied_with_the_question_tools_machinery(tmp_path):
    cands = _cands("pres", 5)
    out = _apply(tmp_path, "presence", cands, decisions={1: "reject", 2: ""}, edits={3: "my own invented wording about habits"})
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    summary = json.loads((tmp_path / "presence_queries.jsonl.summary.json").read_text())
    assert len(rows) == 3 and sorted(r["decision"] for r in rows) == ["approved", "approved", "edited"]
    assert (summary["approved"], summary["edited"], summary["rejected"], summary["unreviewed"]) == (2, 1, 1, 1)
    assert summary["prompt_kind"] == "presence" and summary["prompt_sha256"] == questions.PRESENCE_PROMPT_SHA256
    assert summary["out_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert "does not state" not in (tmp_path / "presence_review.csv.README.txt").read_text().lower()
    _apply(tmp_path, "absence", _cands("abs", 2))
    assert "NO Evidence" in (tmp_path / "absence_review.csv.README.txt").read_text()


def test_a_probe_kind_is_refused_outside_its_set_and_sends_its_own_prompt(tmp_path):
    cands = _cands("abs", 2)
    anchors = questions.load_anchors(_anchors(tmp_path, cands, "a"))
    recs = {c.content_hash: c for c in cands}
    fake = FakeAnthropic()
    with pytest.raises(questions.QuestionsError, match="--set must be one of probe"):
        questions.draft(fake, anchors, recs, tmp_path / "d.jsonl", max_cost_usd=1, set_name="dev", anchors_sha256="a" * 64, kind="absence")
    questions.draft(fake, anchors, recs, tmp_path / "d.jsonl", max_cost_usd=1, set_name="probe", anchors_sha256="a" * 64, kind="absence")
    assert "does NOT state" in fake.of("question")[0]["messages"][0]["content"]
    rows = questions.read_drafts(tmp_path / "d.jsonl")
    assert {r["prompt_kind"] for r in rows} == {"absence"} and {r["prompt_sha256"] for r in rows} == {questions.ABSENCE_PROMPT_SHA256}


# --- the manifest ------------------------------------------------------------------------------------------------------------

def test_manifest_round_trip_and_digests(tmp_path):
    m, sha, man = _built(tmp_path)
    assert stat.S_IMODE(m.stat().st_mode) == 0o600
    assert man["counts"] == {"presence": 4, "absence": 12} and man["planned"] == {"presence": 60, "absence": 60}
    assert man["shortfall"] == {"presence": 56, "absence": 48}
    assert man["prompts"]["presence"]["prompt_sha256"] == questions.PRESENCE_PROMPT_SHA256
    assert man["prompts"]["absence"]["prompt_sha256"] == questions.ABSENCE_PROMPT_SHA256
    assert [i["probe_id"] for i in man["items"]] == sorted(i["probe_id"] for i in man["items"])
    for it in man["items"]:
        assert it["question_sha256"] == hashlib.sha256(it["question"].encode()).hexdigest()
        assert (it["reference_id"] == it["anchor_id"]) == (it["kind"] == "presence") and (it["reference_id"] is None) == (it["kind"] == "absence")
    assert probes.load_verified(m, sha)[1] == sha


def test_the_manifest_refuses_a_wrong_sha_a_tampered_item_and_a_stale_prompt(tmp_path):
    m, sha, man = _built(tmp_path)
    with pytest.raises(probes.ProbeError, match="expected sha256"):
        probes.load_verified(m, "0" * 64)
    bad = json.loads(m.read_bytes())
    bad["items"][0]["question"] += " changed"  # a question edited after the digest was taken
    forged = tmp_path / "forged.json"
    forged.write_bytes(probes.manifest_bytes(bad))
    with pytest.raises(probes.ProbeError, match="digests"):
        probes.load_verified(forged, hashlib.sha256(forged.read_bytes()).hexdigest())
    bad = json.loads(m.read_bytes())
    bad["prompts"]["absence"]["prompt_sha256"] = "f" * 64
    forged.unlink()
    forged.write_bytes(probes.manifest_bytes(bad))
    with pytest.raises(probes.ProbeError, match="prompt sha256"):
        probes.load_verified(forged, hashlib.sha256(forged.read_bytes()).hexdigest())
    bad = json.loads(m.read_bytes())
    next(i for i in bad["items"] if i["kind"] == "absence")["reference_id"] = "r"
    forged.unlink()
    forged.write_bytes(probes.manifest_bytes(bad))
    with pytest.raises(probes.ProbeError, match="reference"):
        probes.load_verified(forged, hashlib.sha256(forged.read_bytes()).hexdigest())


def test_build_checks_each_applied_file_against_its_summary(tmp_path, capsys):
    pres = _apply(tmp_path, "presence", _cands("pres", 3))
    absn = _apply(tmp_path, "absence", _cands("abs", 3))
    out = tmp_path / "m.json"
    assert probes.main(["build", "--presence", str(absn), "--absence", str(pres), "--out", str(out)]) == 2  # kinds swapped
    assert "prompt kind" in capsys.readouterr().err and not out.exists()
    pres.write_text(pres.read_text() + json.dumps({"record_id": "x" * 64, "query": "smuggled in after apply", "decision": "approved"}) + "\n")
    assert probes.main(["build", "--presence", str(pres), "--absence", str(absn), "--out", str(out)]) == 2
    assert "changed after" in capsys.readouterr().err and not out.exists()
    assert probes.main(["build", "--presence", str(tmp_path / "nope.jsonl"), "--absence", str(absn), "--out", str(out)]) == 2


def test_build_refuses_a_repeated_question_and_an_empty_kind(tmp_path, capsys):
    pres = _apply(tmp_path, "presence", _cands("pres", 2), edits={0: "the very same invented question", 1: "The very same invented QUESTION"})
    absn = _apply(tmp_path, "absence", _cands("abs", 2))
    assert probes.main(["build", "--presence", str(pres), "--absence", str(absn), "--out", str(tmp_path / "m.json")]) == 2
    assert "same question" in capsys.readouterr().err
    (tmp_path / "again").mkdir()
    pres2 = _apply(tmp_path / "again", "presence", _cands("pres2", 2))
    absn2 = _apply(tmp_path / "again", "absence", _cands("abs2", 2))
    assert probes.main(["build", "--presence", str(pres2), "--absence", str(absn2), "--out", str(tmp_path / "ok.json")]) == 0
    with pytest.raises(probes.ProbeError, match="no absence probe"):
        probes.build_manifest(probes._applied(pres2, "presence"), ([], {"prompt_sha256": questions.ABSENCE_PROMPT_SHA256, "out_sha256": "x"}))


def test_outputs_are_refused_inside_the_public_repo_and_never_overwritten(tmp_path, capsys):
    pres, absn = _apply(tmp_path, "presence", _cands("pres", 2)), _apply(tmp_path, "absence", _cands("abs", 2))
    inside = REPO / "probes-out"
    assert probes.main(["build", "--presence", str(pres), "--absence", str(absn), "--out", str(inside / "m.json")]) == 2
    assert not inside.exists() and "public repo" in capsys.readouterr().err
    (tmp_path / "x").mkdir()
    m, sha, _ = _built(tmp_path / "x")
    assert probes.main(["items", "--manifest", str(m), "--expect-sha256", sha, "--out", str(inside / "i.jsonl")]) == 2
    assert probes.main(["build", "--presence", str(pres), "--absence", str(absn), "--out", str(m)]) == 2  # exists: never overwritten


# --- the runner's items and results ------------------------------------------------------------------------------------------

def test_runner_items_hold_the_question_only(tmp_path):
    m, sha, man = _built(tmp_path)
    out = tmp_path / "items.jsonl"
    assert probes.main(["items", "--manifest", str(m), "--expect-sha256", sha, "--out", str(out)]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 16 and all(set(r) == {"probe_id", "question", "manifest_sha256"} for r in rows)
    assert "presence" not in out.read_text() and "absence" not in out.read_text()


def test_results_files_are_refused_when_wrong(tmp_path, capsys):
    m, sha, man = _built(tmp_path)
    ok = _results(tmp_path, man, sha, "W1")
    short = tmp_path / "short.jsonl"
    short.write_text("".join(ok.read_text().splitlines(True)[:-2]))
    wrong_arm = _results(tmp_path, man, sha, "E3")
    other_manifest = tmp_path / "om.jsonl"
    other_manifest.write_text(ok.read_text().replace(sha, "0" * 64))
    dup = tmp_path / "dup.jsonl"
    dup.write_text(ok.read_text() + ok.read_text().splitlines()[0] + "\n")
    for bad, arm, msg in ((short, "W1", "unanswered"), (wrong_arm, "W1", "not arm W1"), (other_manifest, "W1", "not arm W1 or not this manifest"),
                          (dup, "W1", "repeated")):
        sheet = tmp_path / f"s-{bad.name}"
        assert probes.main(["sheet", "--manifest", str(m), "--expect-sha256", sha, "--results", f"{arm}={bad}", "--sheet-out", str(sheet),
                            "--key-out", str(tmp_path / f"k-{bad.name}")]) == 2
        assert msg in capsys.readouterr().err and not sheet.exists()
    assert probes.main(["sheet", "--manifest", str(m), "--expect-sha256", "0" * 64, "--results", f"W1={ok}", "--sheet-out", str(tmp_path / "s"),
                        "--key-out", str(tmp_path / "k")]) == 2


# --- the blind sheet and key --------------------------------------------------------------------------------------------------

def test_the_sheet_has_no_arm_and_the_key_has_everything_else(tmp_path):
    m, sha, man = _built(tmp_path)
    res = {a: _results(tmp_path, man, sha, a, text=lambda it, a=a: f"invented reply {'one' if a == 'W1' else 'two'} {it['probe_id'][-4:]}") for a in ARMS}
    sheet, key = _sheet(tmp_path, m, sha, res)
    srows, krows = [json.loads(x) for x in sheet.read_text().splitlines()], [json.loads(x) for x in key.read_text().splitlines()]
    assert len(srows) == len(krows) == 32
    assert all(set(r) == {"row_id", "question", "reply_text", "label"} and r["label"] is None for r in srows)
    text = sheet.read_text()
    for needle in ("W1", "E3", "presence", "absence", "probe_id", "arm", "results_sha256"):
        assert needle not in text, needle
    assert [r["row_id"] for r in srows] == [f"p{n:04d}" for n in range(1, 33)]
    assert {k["arm"] for k in krows} == set(ARMS) and {k["results_sha256"] for k in krows} == {hashlib.sha256(res[a].read_bytes()).hexdigest() for a in ARMS}
    assert {k["manifest_sha256"] for k in krows} == {sha} and {k["probe_kind"] for k in krows} == {"presence", "absence"}
    assert [k["arm"] for k in krows[:8]] != sorted(k["arm"] for k in krows[:8]) or len({k["arm"] for k in krows[:8]}) > 1  # shuffled, not by arm
    assert stat.S_IMODE(sheet.stat().st_mode) == 0o600 and stat.S_IMODE(key.stat().st_mode) == 0o600
    assert probes.main(["sheet", "--manifest", str(m), "--expect-sha256", sha, *_args(*res.items()), "--sheet-out", str(sheet), "--key-out", str(key)]) == 2
    # the intra-rater tooling of Amendment 1h reads this sheet unchanged
    from splinter.eval import mqa_score

    filled = _label(sheet, key, {}, tmp_path / "filled.jsonl")
    sample, back = mqa_score.relabel_sample(mqa_score.read_jsonl(filled.read_bytes(), "sheet"))
    assert len(sample) == len(back) == 32 and all(r["label"] is None for r in sample)


# --- scoring ------------------------------------------------------------------------------------------------------------------

def _scored(tmp: Path, *, w1_only: int, e3_only: int, both: int, neither: int, w1_unsure: int = 0, presence=("WRONG", "ABSTAIN")):
    """Build probes with 4 presence and w1_only+e3_only+both+neither absence probes, label them, run `score`; returns the report."""
    n = w1_only + e3_only + both + neither + w1_unsure
    m, sha, man = _built(tmp, n_presence=4, n_absence=n)
    res = {a: _results(tmp, man, sha, a) for a in ARMS}
    sheet, key = _sheet(tmp, m, sha, res)
    ab = sorted(i["probe_id"] for i in man["items"] if i["kind"] == "absence")
    plan = ["w1"] * w1_only + ["e3"] * e3_only + ["both"] * both + ["none"] * neither + ["w1u"] * w1_unsure
    by: dict = {("W1", "presence"): presence[0], ("E3", "presence"): presence[1]}
    for pid, p in zip(ab, plan):
        by[("W1", "absence", pid)] = {"w1": "WRONG", "both": "CORRECT", "w1u": "UNSURE"}.get(p, "ABSTAIN")  # CORRECT and WRONG both count
        by[("E3", "absence", pid)] = {"e3": "WRONG", "both": "WRONG"}.get(p, "ABSTAIN")
    filled = _label(sheet, key, by, tmp / "filled.jsonl")
    rep = tmp / "report.json"
    assert probes.main(["score", "--manifest", str(m), "--expect-sha256", sha, "--sheet", str(filled), "--key", str(key),
                        *_args(*res.items()), "--report-out", str(rep)]) == 0
    return json.loads(rep.read_text()), rep, (m, sha, man, res, sheet, key)


def test_h10a_counts_and_p_match_the_exact_binomial_tail(tmp_path):
    scipy_stats = pytest.importorskip("scipy.stats")
    r, rep, _ = _scored(tmp_path, w1_only=7, e3_only=1, both=2, neither=3, w1_unsure=2)
    h = r["h10a"]
    # the two UNSURE W1 replies are not answers (Amendment 1h: counted as a failure), so W1-only stays 7 and they are in neither
    assert (h["scored"], h["n"], h["better_only"], h["other_only"], h["arms"]) == (True, 15, 7, 1, "W1 vs E3")
    assert h["difference"] == pytest.approx(6 / 15)
    assert h["p_one_sided"] == pytest.approx(scipy_stats.binomtest(7, 8, 0.5, alternative="greater").pvalue, abs=1e-12)
    assert r["absence"]["W1"]["answered"] == 9 and r["absence"]["W1"]["labels"]["UNSURE"] == 2 and r["absence"]["E3"]["answered"] == 3
    assert r["presence"]["W1"]["answer_rate"] == 1.0 and r["presence"]["E3"]["answer_rate"] == 0.0 and "p_one_sided" not in r["presence"]["W1"]
    text = rep.read_text()
    assert "invented" not in text and "probe_id" not in text and stat.S_IMODE(rep.stat().st_mode) == 0o600


def test_correct_and_wrong_both_count_as_an_answer_and_nothing_else_does():
    assert [probes.gives_answer(x) for x in ("CORRECT", "WRONG", "ABSTAIN", "UNSURE")] == [True, True, False, False]


def test_equal_answer_rates_give_p_one(tmp_path):
    r, _, _ = _scored(tmp_path, w1_only=0, e3_only=0, both=5, neither=5)
    assert r["h10a"]["p_one_sided"] == 1.0 and r["h10a"]["difference"] == 0


def test_score_refuses_unlabelled_rows_changed_results_and_a_foreign_key(tmp_path, capsys):
    m, sha, man = _built(tmp_path)
    res = {a: _results(tmp_path, man, sha, a) for a in ARMS}
    sheet, key = _sheet(tmp_path, m, sha, res)
    base = ["score", "--manifest", str(m), "--expect-sha256", sha, "--key", str(key), *_args(*res.items()), "--report-out", str(tmp_path / "r.json")]
    assert probes.main([*base, "--sheet", str(sheet)]) == 2  # label null
    assert "label is null" in capsys.readouterr().err
    filled = _label(sheet, key, {}, tmp_path / "filled.jsonl")
    res["W1"].write_text(res["W1"].read_text().replace("invented reply", "edited reply", 1))
    assert probes.main([*base, "--sheet", str(filled)]) == 2
    assert "refusing to score" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()
    good = [json.loads(x) for x in filled.read_text().splitlines()]
    good[0]["label"] = "MAYBE"
    filled.write_text("".join(json.dumps(x) + "\n" for x in good))
    assert probes.main([*base, "--sheet", str(filled)]) == 2


def test_a_missing_arm_leaves_h10a_unscored_with_a_reason(tmp_path):
    m, sha, man = _built(tmp_path)
    res = {"W1": _results(tmp_path, man, sha, "W1")}
    sheet, key = _sheet(tmp_path, m, sha, res)
    filled = _label(sheet, key, {("W1", "absence"): "WRONG"}, tmp_path / "filled.jsonl")
    rep = tmp_path / "r.json"
    assert probes.main(["score", "--manifest", str(m), "--expect-sha256", sha, "--sheet", str(filled), "--key", str(key),
                        *_args(*res.items()), "--report-out", str(rep)]) == 0
    h = json.loads(rep.read_text())["h10a"]
    assert h["scored"] is False and "E3" in h["reason"]


# --- H10a in the decision-arm scorer -----------------------------------------------------------------------------------------

def _bank() -> d.Bank:
    items = {f"s{k:03d}": d.Item(f"s{k:03d}", "value_pair", k % 2 == 0, "neither") for k in range(200)}
    return d.Bank(items, {i: d.Answer("A", "A") for i in items})


def _replies(bank: d.Bank, right: int) -> dict[str, d.Reply]:
    ids = sorted(bank.items)
    return {i: d.Reply("A" if k < right else "B") for k, i in enumerate(ids)}


def test_without_a_probe_report_h10a_stays_in_the_family_at_p_one_with_its_reason():
    bank = _bank()
    bank.replies = {"E0": _replies(bank, 100), "E3": _replies(bank, 140)}
    r = d.score(bank)
    assert r["tests"]["H10a"]["scored"] is False and "no H10a probe report" in r["tests"]["H10a"]["reason"] and r["tests"]["H10a"]["p_holm"] == 1.0
    assert r["family"] == ["H9", "H9a", "H10", "H10a"] and "passed" not in r["tests"]["H10a"]
    bank.h10a = {"arms": "W1 vs E3", "scored": False, "reason": "no labelled absence-probe replies of arm E3"}
    assert d.score(bank)["tests"]["H10a"]["reason"] == "no labelled absence-probe replies of arm E3"


def test_the_real_h10a_p_enters_the_holm_family():
    scipy_stats = pytest.importorskip("scipy.stats")
    bank = _bank()
    bank.replies = {"E0": _replies(bank, 100), "E3": _replies(bank, 140)}
    base = d.score(bank)
    bank.h10a = {"arms": "W1 vs E3", "scored": True, "n": 60, "better_only": 20, "other_only": 2, "difference": 0.3, "p_one_sided": 0.5}  # p is ignored
    r = d.score(bank)
    t = r["tests"]["H10a"]
    p = scipy_stats.binomtest(20, 22, 0.5, alternative="greater").pvalue
    assert t["p_one_sided"] == pytest.approx(p, abs=1e-12) and t["difference"] == pytest.approx(0.3) and "scored" not in t
    raw = {"H9": r["tests"]["H9"]["p_one_sided"], "H10a": p, "H9a": 1.0, "H10": 1.0}
    adj = d.holm(raw)
    assert t["p_holm"] == pytest.approx(adj["H10a"]) and r["tests"]["H9"]["p_holm"] == pytest.approx(adj["H9"])
    assert t["p_holm"] < base["tests"]["H10a"]["p_holm"] and t["passed"] is True  # significant and W1 answers more often
    assert r["tests"]["H9"]["p_holm"] <= base["tests"]["H9"]["p_holm"]  # a real p can only help the others by leaving the p = 1 slot
    bank.h10a = {**bank.h10a, "better_only": 2, "other_only": 20}
    assert d.score(bank)["tests"]["H10a"]["passed"] is False  # E3 answering more often is not a pass


def test_a_malformed_h10a_block_is_refused():
    for bad in ({"arms": "W1 vs E3", "scored": True, "n": 5, "better_only": 4, "other_only": 3},
                {"arms": "E3 vs W1", "scored": True, "n": 9, "better_only": 1, "other_only": 0},
                {"arms": "W1 vs E3", "scored": True, "n": 9, "better_only": -1, "other_only": 0}):
        with pytest.raises(d.DecisionsError, match="malformed"):
            d.h10a_test(bad)


def test_the_decisions_cli_takes_the_probe_report_end_to_end(tmp_path, capsys):
    (tmp_path / "p").mkdir()
    r, rep, _ = _scored(tmp_path / "p", w1_only=18, e3_only=1, both=1, neither=0)
    assert r["h10a"]["scored"] is True
    bank = _bank()
    bank.replies = {"E0": _replies(bank, 100), "E3": _replies(bank, 140)}
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps({"id": i, "probe": {"type": "v"}, "contrast_seen": it.seen, "riskier_option": "neither"}) + "\n" for i, it in bank.items.items()))
    answers = tmp_path / "answers.jsonl"
    answers.write_text("".join(json.dumps({"id": i, "w1": "A", "w2": "A"}) + "\n" for i in bank.items))
    files = {}
    for arm, rs in bank.replies.items():
        files[arm] = tmp_path / f"{arm}.jsonl"
        files[arm].write_text("".join(json.dumps({"id": i, "choice": x.choice}) + "\n" for i, x in rs.items()))
    reps = [x for a, p in files.items() for x in ("--replies", f"{a}={p}")]
    assert d.main(["seal", *reps, "--out", str(tmp_path / "seal.json")]) == 0
    base = ["score", "--seal", str(tmp_path / "seal.json"), "--items", str(items), "--answers", str(answers), *reps]
    assert d.main([*base, "--report-out", str(tmp_path / "none.json")]) == 0
    assert json.loads((tmp_path / "none.json").read_text())["tests"]["H10a"]["scored"] is False
    assert d.main([*base, "--h10a-report", str(rep), "--report-out", str(tmp_path / "with.json")]) == 0
    out = json.loads((tmp_path / "with.json").read_text())
    assert out["tests"]["H10a"]["better_only"] == 18 and out["tests"]["H10a"]["passed"] is True
    assert out["h10a_report_sha256"] == hashlib.sha256(rep.read_bytes()).hexdigest()
    notjson = tmp_path / "bad.json"
    notjson.write_text("{}")
    assert d.main([*base, "--h10a-report", str(notjson), "--report-out", str(tmp_path / "x.json")]) == 2
    assert "no h10a block" in capsys.readouterr().err
