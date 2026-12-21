"""The ADR 0006 adapter arms B1 to B3 and the scoring of H6a and H6b. Synthetic data only; no model is loaded."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from elicitation_fixtures import AS_OF, ELICIT_AT, bank_files, elicited
from learner_fakes import FakeProfileLLM
from splinter.eval import decision_runner as dr
from splinter.eval import decisions as d
from splinter.eval import elicitation_arms as ea
from splinter.eval.testset import FrozenTestSet
from splinter.learners import Grant, Learner, PreferenceReranker, Scope
from splinter.learners.feedback import decision_pair
from splinter.twin.guidance import ExemplarSet
from splinter.twin.vignettes import HeldOutSet, VignetteBank
from test_eval_decisions import _arm, _bank

WORDS = ("walk", "read", "cook", "call", "save", "rest")


def embed(texts, *, query=False):
    """A toy embedder: whether each word is in the option (the last line), L2-normalised."""
    out = np.array([[float(w in t.splitlines()[-1]) for w in WORDS] + [0.1] for t in texts])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def pairs(n=8, scope=Scope(), at=ELICIT_AT):
    """The synthetic Owner always chooses walking over reading."""
    return [decision_pair(f"p{i}", at + timedelta(minutes=i), scope, situation=f"Free hour {i}.", chosen="walk out", rejected="read in")
            for i in range(n)]


# --- the reranker ---------------------------------------------------------------------------------------------------------

def test_the_reranker_learns_the_planted_preference_and_keeps_the_seam():
    r = PreferenceReranker(embed)
    assert isinstance(r, Learner)
    r.observe("o", pairs())
    scores, fit = r.scores("o", AS_OF, None, "A new evening.", ["read a book", "walk home"])
    assert scores[1] > scores[0] and fit["pairs"] == 8 and len(fit["weights_sha256"]) == 64
    assert r.guidance("o", AS_OF, None, "x").text == ""
    assert r.pair_accuracy("o", AS_OF)["accuracy"] == 1.0


def test_the_reranker_uses_nothing_after_the_as_of_and_nothing_a_grant_may_not_see():
    r = PreferenceReranker(embed)
    r.observe("o", pairs(scope=Scope(vault=True)))
    assert r.scores("o", ELICIT_AT - timedelta(days=1), None, "s", ["walk", "read"]) == (None, {"pairs": 0})
    assert r.scores("o", AS_OF, Grant("g", frozenset({"work"})), "s", ["walk", "read"])[0] is None
    assert r.scores("another", AS_OF, None, "s", ["walk", "read"])[0] is None


# --- the arms -------------------------------------------------------------------------------------------------------------

class Base:
    def __init__(self):
        self.frozen, self.database, self.guidance = FrozenTestSet(["aa" * 32]), "db", None
        self.embedder, self.config = SimpleNamespace(embed=embed, name="toy"), SimpleNamespace(owner_id="o")

    def derived(self, **kw):
        out = Base()
        out.__dict__.update(self.__dict__ | kw)
        return out


def exemplar_set(tmp_path) -> ExemplarSet:
    f = bank_files(tmp_path)
    return ExemplarSet.build(VignetteBank.load(f.bank), ea.load_events(f.answers), heldout=HeldOutSet.load(f.manifest))


def b1_profile(tmp_path, ex):
    path = tmp_path / "b1_profile.json"
    path.write_text(json.dumps(ea.build_exemplar_profile(ex, FakeProfileLLM(), model="fake")), encoding="utf-8")
    return path, ea.file_sha256(path)


def adapters(tmp_path, **run_changes) -> tuple[Path, Path]:
    """A3's adapter and a DPO adapter on it, with the run.json the trainer writes."""
    paths = []
    for name, raw in (("a3", b"sft weights"), ("b3", b"dpo weights")):
        p = tmp_path / name
        p.mkdir(exist_ok=True)
        (p / "adapter_model.safetensors").write_bytes(raw)
        paths.append(p)
    a3, b3 = paths
    run = {"stage": "dpo", "status": "completed", "adapter_sha256": hashlib.sha256(b"dpo weights").hexdigest(),
           "init_adapter_sha256": hashlib.sha256(b"sft weights").hexdigest(),
           "data": {"rows_by_source": {"decision": 4}, "exemplars": {"exemplar_set_sha256": "e" * 64, "pairs": 2, "pairs_with_frozen_text": 0}}}
    (b3 / "run.json").write_text(json.dumps(run | run_changes), encoding="utf-8")
    return b3, a3


def test_the_b_arms_hide_the_elicited_records_and_add_only_their_adapter(tmp_path):
    el, ex = elicited(tmp_path), exemplar_set(tmp_path)
    prof = b1_profile(tmp_path, ex)
    profile = ea.load_exemplar_profile(prof[0], prof[1], ex, "o")
    b3_dir, a3_dir = adapters(tmp_path)
    b1 = ea.build_arm("B1", Base(), elicited=el, profile=profile, exemplars=ex)
    b2 = ea.build_arm("B2", Base(), elicited=el, exemplars=ex, b2_candidates="samples")
    b3 = ea.build_arm("B3", Base(), elicited=el, b3=ea.check_b3_adapter(b3_dir, a3_dir))
    for ctx in (b1, b2, b3):
        assert isinstance(ctx.service.frozen, ea.ArmFrozen) and ctx.service.frozen.blocks(next(iter(el.ids)))
        assert ctx.facts["elicited_visible"] is False and ctx.facts["exemplars"] == 0
    assert b1.service.guidance.learner is not None and b1.service.guidance.exemplars is None
    assert b1.facts["profile_sha256"] == prof[1] and b1.facts["exemplar_set_sha256"] == ex.sha256
    assert b2.service.guidance is None and b2.reranker is not None and b2.facts["b2_pair_accuracy"]["n"] == 2
    assert b3.service.guidance is None and b3.facts["b3_adapter_sha256"] != b3.facts["a3_adapter_sha256"]


@pytest.mark.parametrize("arm, kw, why", [("B1", {}, "learned profile"), ("B2", {}, "exemplar decision pairs"),
                                          ("B2", {"exemplars": True}, "--b2-candidates"), ("B3", {}, "--a3-adapter")])
def test_a_b_arm_refuses_a_missing_input_or_choice(tmp_path, arm, kw, why):
    if kw:
        kw = {"exemplars": exemplar_set(tmp_path)}
    with pytest.raises(ea.ArmError, match=why):
        ea.build_arm(arm, Base(), elicited=elicited(tmp_path), **kw)


def test_b1s_profile_is_refused_for_another_exemplar_set_or_as_e2s(tmp_path):
    ex = exemplar_set(tmp_path)
    path, sha = b1_profile(tmp_path, ex)
    with pytest.raises(ea.ArmError, match="another exemplar set"):
        ea.load_exemplar_profile(path, sha, ExemplarSet(ex.bank_version, ex.items[:1]), "o")
    with pytest.raises(ea.ArmError, match="not a elicited_profile/1"):
        ea.load_profile(path, sha, elicited(tmp_path), "o")


def test_b3_refuses_a3s_own_adapter_and_an_adapter_that_is_not_a_dpo_stage_on_it(tmp_path):
    b3, a3 = adapters(tmp_path)
    with pytest.raises(ea.ArmError, match="A3's own adapter"):
        ea.check_b3_adapter(a3, a3)
    for key, value in (("stage", "sft"), ("status", "failed"), ("init_adapter_sha256", "0" * 64), ("adapter_sha256", "0" * 64)):
        adapters(tmp_path, **{key: value})
        with pytest.raises(ea.ArmError, match=key):
            ea.check_b3_adapter(b3, a3)
    for data in ({}, {"exemplars": None}, {"exemplars": {"pairs": 0, "exemplar_set_sha256": "e" * 64}}):
        adapters(tmp_path, data=data)
        with pytest.raises(ea.ArmError, match="exemplar decision pair"):
            ea.check_b3_adapter(b3, a3)
    (b3 / "run.json").unlink()
    with pytest.raises(ea.ArmError, match="run.json"):
        ea.check_b3_adapter(b3, a3)


def test_the_flags_load_each_b_arms_inputs(tmp_path):
    ex = exemplar_set(tmp_path)
    prof, prof_sha = b1_profile(tmp_path, ex)
    b3, a3 = adapters(tmp_path)
    el = elicited(tmp_path)
    f = bank_files(tmp_path)
    args = SimpleNamespace(elicited_records=tmp_path / "elicited.jsonl", expect_elicited_sha256=el.sha256,
                           elicitation_closed=el.closed.isoformat(), profile=prof, expect_profile_sha256=prof_sha, exemplar_bank=f.bank,
                           exemplar_answers=f.answers, heldout_manifest=f.manifest, clen_seed=1, b2_candidates=None, adapter=str(b3),
                           a3_adapter=str(a3))
    assert ea.load_arm_inputs(args, "B1", "o").profile is not None
    with pytest.raises(ea.ArmError, match="--b2-candidates"):
        ea.load_arm_inputs(args, "B2", "o")
    assert ea.load_arm_inputs(args, "B3", "o").b3["b3_run_sha256"]
    args.a3_adapter = None
    with pytest.raises(ea.ArmError, match="--a3-adapter"):
        ea.load_arm_inputs(args, "B3", "o")


def test_the_exemplar_profile_cli_writes_the_file(tmp_path, capsys):
    f = bank_files(tmp_path)
    out = tmp_path / "p.json"
    rc = ea.main(["build-exemplar-profile", "--exemplar-bank", str(f.bank), "--exemplar-answers", str(f.answers),
                  "--heldout-manifest", str(f.manifest), "--out", str(out)], llm_factory=FakeProfileLLM)
    assert rc == 0 and out.stat().st_mode & 0o777 == 0o600
    assert json.loads(capsys.readouterr().out)["exemplar_pairs"] == 2


@pytest.mark.parametrize("mode, reply, samples, want", [
    ("samples", "B. read", ["B", "A", None, "B", "B"], "A"),  # the reranker prefers A (walk), which A3 drew once
    ("samples", "B. read", ["B"] * 5, "B"),  # A3 never drew A: it cannot be picked
    ("options", "B. read", ["B"] * 5, "A"),
])
def test_b2_picks_between_the_candidates(tmp_path, mode, reply, samples, want):
    r = PreferenceReranker(embed)
    r.observe("owner", pairs())
    backend = object.__new__(dr.ArmDecisionBackend)
    backend.ctx = SimpleNamespace(reranker=r, b2_candidates=mode, service=SimpleNamespace(config=SimpleNamespace(owner_id="owner")))
    item = dr.HeldOutItem("h", "A free hour.", {"a": "walk out", "b": "read in"})
    got = backend._rerank(item, AS_OF, {"reply_text": reply, "p_a": 0.2, "samples": samples, "sample_texts": [f"{s}." for s in samples]})
    assert dr.parse_choice(got["reply_text"]) == want
    assert got["a3_choice"] == "B" and got["a3_p_a"] == 0.2 and "p_a" not in got and "samples" not in got


# --- H6a and H6b ----------------------------------------------------------------------------------------------------------

H6 = {"baseline": "E0", "best": "B1", "items": "stable"}


def test_h6_finds_a_planted_effect_and_reports_it_for_the_secondary_family():
    bank = _bank()
    bank.replies = {"E0": _arm(bank, 100), "B1": _arm(bank, 130), "B3": _arm(bank, 150)}
    bank.h6 = H6
    r = d.score(bank)
    a, b = r["h6_tests"]["H6a"], r["h6_tests"]["H6b"]
    assert (a["better_only"], a["other_only"], a["difference_at_least_5pp"]) == (30, 0, True)
    assert a["p_one_sided"] == pytest.approx(0.5 ** 30) and b["p_one_sided"] == pytest.approx(0.5 ** 20)
    assert r["secondary_family_input"] == {"H5b": 1.0, "H6a": a["p_one_sided"], "H6b": b["p_one_sided"]}
    assert r["family"] == list(d.FAMILY)  # the elicitation family is unchanged


def test_h6_on_a_null_is_not_significant():
    bank = _bank()
    bank.replies = {"E0": _arm(bank, 100), "B1": _arm(bank, 100, offset=4), "B3": _arm(bank, 100, offset=2)}
    bank.h6 = H6
    r = d.score(bank)
    assert r["h6_tests"]["H6a"]["difference"] == 0 and r["h6_tests"]["H6a"]["difference_at_least_5pp"] is False
    assert all(p > 0.05 for p in r["secondary_family_input"].values())


def test_h6_takes_the_wave_it_is_told_and_an_arm_not_run_goes_in_at_one():
    bank = _bank()
    bank.replies = {"E0": _arm(bank, 100), "B1": _arm(bank, 130)}
    for items, n in (("stable", 160), ("w1", 200), ("w2", 200)):
        bank.h6 = H6 | {"items": items}
        r = d.score(bank)
        assert r["h6_tests"]["H6a"]["n"] == n
        assert r["h6_tests"]["H6b"]["scored"] is False and r["secondary_family_input"]["H6b"] == 1.0


@pytest.mark.parametrize("h6", [None, {}, H6 | {"best": "B3"}, H6 | {"baseline": "B1"}, H6 | {"items": None}])
def test_h6_has_no_default_choice(h6):
    bank = _bank()
    bank.replies, bank.h6 = {"E0": _arm(bank, 100), "B1": _arm(bank, 100)}, h6
    with pytest.raises(d.DecisionsError, match="before the answers are opened"):
        d.score(bank)


def test_the_h6_choices_are_sealed_before_the_answers(tmp_path):
    bank = _bank(20, 4)
    paths = {}
    for arm, right in (("E0", 5), ("B1", 12)):
        paths[arm] = tmp_path / f"{arm}.jsonl"
        paths[arm].write_text("".join(json.dumps({"id": i, "choice": r.choice}) + "\n" for i, r in _arm(bank, right).items()))
    with pytest.raises(d.DecisionsError, match="--h6a-best"):
        d.seal(paths, {"baseline": "E0", "items": "stable"})
    seal = d.seal(paths, H6)
    assert seal["h6"] == H6
    items, answers = tmp_path / "items.jsonl", tmp_path / "answers.jsonl"
    items.write_text("".join(json.dumps({"id": i.id, "contrast_seen": i.seen, "riskier_option": i.riskier}) + "\n" for i in bank.items.values()))
    answers.write_text("".join(json.dumps({"id": i, "w1": a.w1, "w2": a.w2}) + "\n" for i, a in bank.answers.items()))
    seal_file, report = tmp_path / "seal.json", tmp_path / "report.json"
    argv = ["score", "--seal", str(seal_file), "--items", str(items), "--answers", str(answers), "--report-out", str(report)]
    argv += [x for arm, p in paths.items() for x in ("--replies", f"{arm}={p}")]
    seal_file.write_text(json.dumps({"sealed_replies": seal["sealed_replies"]}))
    assert d.main(argv) == 2 and not report.exists()
    seal_file.write_text(json.dumps(seal))
    assert d.main(argv) == 0 and json.loads(report.read_text())["h6_choices"] == H6
