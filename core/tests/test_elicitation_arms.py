"""Elicitation arms E1 to E3 and their controls (`eval.elicitation_arms`), without a database: the elicited export, the learned
profile file, hiding by id, Clen's filler, the arm table and what each arm refuses. Invented text only."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from elicitation_fixtures import AS_OF, CLOSED, ELICIT_AT, bank_files, elicited, elicited_file, elicited_rows, profile_file, write_jsonl
from learner_fakes import FakeProfileLLM
from splinter.eval import elicitation_arms as ea
from splinter.eval.decisions import ARMS
from splinter.eval.retrieval_bench import approx_tokens
from splinter.eval.testset import FrozenTestSet
from splinter.store.retrieval import Line, RetrievedUnit
from splinter.twin.vignettes import VignetteError
from file_modes import owner_only

UTC = timezone.utc


# --- the arm table ---------------------------------------------------------------------------------------------------------

def test_the_arm_table_is_amendment_1g_item_7():
    s = ea.SPECS
    assert tuple(s) == ARMS == ("E0", "E1", "E2", "E3", "Cø", "Clen", "W1", "W2", "B1", "B2", "B3", "A0")
    reads = {a: (x.elicited, x.profile, x.exemplars) for a, x in s.items()}
    assert reads["E0"] == (False, False, False) and reads["E1"] == (True, False, False)
    assert reads["E2"] == (True, True, False) and reads["E3"] == (True, True, True)
    assert reads["W2"] == reads["E3"] and reads["W1"] == reads["E0"]  # W2 is W1's adapter with E3's context; W1 has E0's
    assert s["Cø"].bare and s["Clen"].filler and not s["E3"].filler
    assert {a: x.generator for a, x in s.items()} == {"E0": "A3", "E1": "A3", "E2": "A3", "E3": "A3", "Cø": "A3", "Clen": "A3", "W1": "W1", "W2": "W1",
                                                    "B1": "A3", "B2": "A3", "B3": "B3", "A0": "base"}


# --- the elicited export ---------------------------------------------------------------------------------------------------

def test_the_export_is_checked_against_its_sha256_and_must_be_owner_elicitation_records_dated_by_e(tmp_path):
    path, sha = elicited_file(tmp_path)
    el = ea.load_elicited(path, sha, CLOSED)
    assert len(el.rows) == 3 and el.sha256 == sha and el.ids == {r["content_hash"] for r in elicited_rows()}
    assert [e.kind for e in el.evidence()] == ["record"] * 3 and el.evidence()[0].ts == ELICIT_AT
    with pytest.raises(ea.ArmError, match="refusing to run"):
        ea.load_elicited(path, "0" * 64, CLOSED)
    with pytest.raises(ea.ArmError, match="needs a time zone"):
        ea.load_elicited(path, sha, datetime(2026, 1, 12))
    with pytest.raises(ea.ArmError, match="dated after E"):
        ea.load_elicited(path, sha, ELICIT_AT)  # E before the last answer: the elicitation had not closed
    other, other_sha = elicited_file(tmp_path, [dict(elicited_rows()[0], source_kind="whatsapp")], "other.jsonl")
    with pytest.raises(ea.ArmError, match="not an Owner-authored elicitation Record"):
        ea.load_elicited(other, other_sha, CLOSED)
    empty, empty_sha = elicited_file(tmp_path, [], "empty.jsonl")
    with pytest.raises(ea.ArmError, match="no Records"):
        ea.load_elicited(empty, empty_sha, CLOSED)


# --- the learned profile ---------------------------------------------------------------------------------------------------

def test_the_profile_is_built_through_the_learner_and_loaded_back_as_the_same_statements(tmp_path):
    el = elicited(tmp_path)
    llm = FakeProfileLLM()
    data = ea.build_profile(el, llm, model="fake")
    assert data["format"] == ea.PROFILE_FORMAT and data["elicited_records_sha256"] == el.sha256 and data["elicited_records"] == 3
    assert data["sections"] == ["values", "habits", "decisions", "tastes"] and len(data["prompt_sha256"]) == 64
    assert len(data["statements"]) == 3 and all(s["cites"] and set(s["cites"]) <= el.ids for s in data["statements"])
    assert all(len(r["new"]) <= 40 for r in llm.requests)  # the learner's own batching, over the elicited Records only
    path, sha = profile_file(tmp_path, el)
    learner, got_sha = ea.load_profile(path, sha, el, "owner-1")
    assert got_sha == sha
    g = learner.guidance("owner-1", AS_OF, None, "q")
    assert "quiet mornings and honest friends zzvalue" in g.text and set(g.cited) == el.ids
    assert learner.guidance("owner-1", ELICIT_AT - timedelta(days=1), None, "q").text == ""  # nothing is used from after the As-of date


def test_a_profile_of_another_export_a_changed_file_or_a_stale_section_list_is_refused(tmp_path):
    el = elicited(tmp_path)
    path, sha = profile_file(tmp_path, el)
    with pytest.raises(ea.ArmError, match="refusing to run"):
        ea.load_profile(path, "0" * 64, el, "o")
    data = json.loads(path.read_text())
    for edit, why in (({"elicited_records_sha256": "f" * 64}, "another elicited export"), ({"sections": ["values"]}, "section list"),
                      ({"format": "x"}, "not a elicited_profile/1"), ({"statements": [{"section": "values", "text": "t", "cites": ["nope"]}]}, "do not support")):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(data | edit))
        with pytest.raises(ea.ArmError, match=why):
            ea.load_profile(bad, ea.file_sha256(bad), el, "o")


def test_a_profile_model_that_cites_nothing_writes_nothing():
    class Empty:
        def __call__(self, system, user):
            return json.dumps({"statements": [{"section": "values", "text": "x", "cites": ["not-a-record"]}]})

    with pytest.raises(ea.ArmError, match="no statement"):
        ea.build_profile(SimpleNamespace(evidence=lambda: elicited_evidence(), closed=CLOSED, sha256="s", rows=()), Empty(), model="m")


def elicited_evidence():
    from splinter.learners import Evidence, Scope

    return [Evidence("r1", ELICIT_AT, "record", "invented answer", Scope())]


def test_build_profile_cli_writes_a_private_file_and_prints_its_sha256(tmp_path, capsys):
    path, sha = elicited_file(tmp_path)
    out = tmp_path / "out" / "profile.json"
    argv = ["build-profile", "--elicited-records", str(path), "--expect-elicited-sha256", sha, "--elicitation-closed", CLOSED.isoformat(), "--out", str(out)]
    assert ea.main(argv, llm_factory=FakeProfileLLM) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["profile_sha256"] == ea.file_sha256(out) and printed["statements"] == 3 and owner_only(out)
    assert ea.main(argv, llm_factory=FakeProfileLLM) == 2  # never overwrites
    assert ea.main([*argv[:4], "0" * 64, *argv[5:]], llm_factory=FakeProfileLLM) == 2 and "refusing to run" in capsys.readouterr().err
    inside = ea.__file__.replace("eval/elicitation_arms.py", "inside.json")
    assert ea.main([*argv[:-1], inside], llm_factory=FakeProfileLLM) == 2 and "public repo" in capsys.readouterr().err


# --- hiding ----------------------------------------------------------------------------------------------------------------

def test_arm_frozen_blocks_the_frozen_set_and_the_hidden_records():
    base = FrozenTestSet(["aa" * 32], sha256="s" * 64, context_ids=["bb" * 32])
    af = ea.ArmFrozen(base, frozenset({"cc" * 32}))
    assert af.blocks(bytes.fromhex("aa" * 32)) and af.blocks("bb" * 32) and af.blocks(bytes.fromhex("cc" * 32)) and af.blocks("cc" * 32)
    assert not af.blocks("dd" * 32) and af.sha256 == "s" * 64 and af.ids == base.ids
    assert ea.ArmFrozen(None, frozenset({"cc" * 32})).blocks("cc" * 32) and not ea.ArmFrozen(None, frozenset()).blocks("cc" * 32)


# --- Clen's filler ---------------------------------------------------------------------------------------------------------

def line(n: int, text: str, when=datetime(2025, 5, 1, tzinfo=UTC)) -> Line:
    return Line(bytes([n]) * 32, when + timedelta(minutes=n), "owner", text)


def pool(k=12):
    return [(line(i, " ".join(f"w{i}x{j}" for j in range(4 + i % 5))), "thread-a") for i in range(1, k + 1)]


def unit(ln: Line) -> RetrievedUnit:
    return RetrievedUnit(b"u" + ln.record_id, ln.event_date, "thread-a", 1.0, (ln,))


def test_fit_tokens_is_the_longest_word_prefix_within_the_budget():
    text = "one two three four five six seven eight nine ten"
    for n in (1, 2, 5, 9, 13):
        cut = ea.fit_tokens(text, n)
        assert approx_tokens(cut) <= n and (cut == text or approx_tokens(text.split(" ", len(cut.split()))[-1] and " ".join(text.split()[:len(cut.split()) + 1])) > n)
    assert ea.fit_tokens(text, 0) == "" and ea.fit_tokens(text, 100) == text


def test_the_filler_matches_the_target_in_tokens_and_is_the_same_for_the_same_item_and_seed():
    retrieved = unit(pool()[0][0])
    plan = ea.FillerPlan(pool(), seed=7)
    plan.begin("item-1", 40)
    out = plan.extend([retrieved], datetime(2026, 1, 1, tzinfo=UTC))
    added = [ln for u in out for ln in u.lines if ln.record_id != retrieved.lines[0].record_id]
    got = sum(approx_tokens(ln.text) for ln in added)
    assert got == plan.stats["added_tokens"] and 0 <= 40 - got <= 1  # a word steps the count by 1 or 2: at most one token under
    assert plan.stats == {"target_tokens": 40, "added_tokens": got, "records": len(added), "short": False}
    assert retrieved.lines[0].record_id in {ln.record_id for u in out for ln in u.lines}  # E0's units are kept
    assert [u.start_date for u in out] == sorted(u.start_date for u in out)  # in time order
    again = ea.FillerPlan(pool(), seed=7)
    again.begin("item-1", 40)
    assert [u.lines for u in again.extend([retrieved], datetime(2026, 1, 1, tzinfo=UTC))] == [u.lines for u in out]
    other_item = ea.FillerPlan(pool(), seed=7)
    other_item.begin("item-2", 40)
    assert [u.lines for u in other_item.extend([retrieved], datetime(2026, 1, 1, tzinfo=UTC))] != [u.lines for u in out]


def test_the_filler_fills_even_a_two_token_gap():
    """At most one token under, whatever the draw: a gap of two is filled by the first word of the next Record that has a short one."""
    when, now = datetime(2025, 5, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)
    text = "ok seven more plain words follow here"
    lines = [(Line(bytes([n]) * 32, when, "owner", text), f"t{n}") for n in range(1, 9)]
    target = 2 * approx_tokens(text) + 2
    for item in ("h1", "h2", "h3"):
        plan = ea.FillerPlan(lines)
        plan.begin(item, target)
        plan.extend([], now)
        assert target - 1 <= plan.stats["added_tokens"] <= target and plan.stats["records"] == 3 and not plan.stats["short"], (item, plan.stats)


def test_the_filler_never_draws_a_record_e0_retrieved_a_blocked_one_or_one_not_yet_written():
    p = pool()
    taken = [unit(ln) for ln, _ in p[:3]]
    frozen = FrozenTestSet([p[3][0].record_id.hex()])
    plan = ea.FillerPlan(p, seed=1, frozen=frozen)
    plan.begin("i", 10_000)
    out = plan.extend(taken, datetime(2026, 1, 1, tzinfo=UTC))
    drawn = {ln.record_id for u in out for ln in u.lines} - {ln.record_id for u in taken for ln in u.lines}
    assert drawn and not drawn & {p[3][0].record_id} and drawn.isdisjoint({ln.record_id for ln, _ in p[:3]})
    assert plan.stats["short"] is True and plan.stats["added_tokens"] < 10_000  # the pool ran out: said so
    plan.begin("i", 10_000)
    assert plan.extend([], datetime(2025, 5, 1, 0, 3, tzinfo=UTC)) and all(  # As-of: only what is dated before it
        ln.event_date < datetime(2025, 5, 1, 0, 3, tzinfo=UTC) for u in plan.extend([], datetime(2025, 5, 1, 0, 3, tzinfo=UTC)) for ln in u.lines)
    with pytest.raises(ea.ArmError, match="no item begun"):
        ea.FillerPlan(p).extend([], AS_OF)


def test_the_passive_pool_leaves_out_elicited_records_post_e_records_and_empty_media(tmp_path):
    el = elicited(tmp_path)
    passive = [{"source_kind": "whatsapp", "event_date": "2025-05-01T10:00:00+00:00", "author": "owner", "thread": "t", "text": "plain words here",
                "quotable": True, "trainable": True, "content_hash": "01" * 32},
               {"source_kind": "whatsapp", "event_date": "2026-02-01T10:00:00+00:00", "author": "owner", "thread": "t", "text": "after E words",
                "quotable": True, "trainable": True, "content_hash": "02" * 32},
               {"source_kind": "whatsapp", "event_date": "2025-05-02T10:00:00+00:00", "author": "owner", "thread": "t", "text": "<Media omitted>",
                "quotable": True, "trainable": True, "content_hash": "03" * 32},
               *elicited_rows()]
    got = ea.load_passive(write_jsonl(tmp_path / "records.jsonl", passive), el)
    assert [ln.record_id.hex() for ln, _ in got] == ["01" * 32]


# --- what each arm needs ---------------------------------------------------------------------------------------------------

class FakeBase:
    """The AskService face `build_arm` uses: `frozen`, `database`, `derived`."""

    def __init__(self):
        self.frozen, self.database, self.guidance, self.generator = FrozenTestSet(["aa" * 32]), "db", None, "gen"

    def derived(self, **kw):
        out = FakeBase()
        out.__dict__.update(self.__dict__ | kw)
        return out


def args_for(tmp_path, **kw):
    el_path, el_sha = elicited_file(tmp_path)
    el = ea.load_elicited(el_path, el_sha, CLOSED)
    prof, prof_sha = profile_file(tmp_path, el)
    files = bank_files(tmp_path)
    base = dict(elicited_records=el_path, expect_elicited_sha256=el_sha, elicitation_closed=CLOSED.isoformat(), profile=prof,
                expect_profile_sha256=prof_sha, exemplar_bank=files.bank, exemplar_answers=files.answers, heldout_manifest=files.manifest,
                passive_records=None, clen_seed=ea.CLEN_SEED)
    return SimpleNamespace(**(base | kw))


@pytest.mark.parametrize("arm, flag", [("E0", "elicited_records"), ("E1", "expect_elicited_sha256"), ("E1", "elicitation_closed"),
                                      ("E2", "profile"), ("E2", "expect_profile_sha256"), ("E3", "exemplar_bank"), ("E3", "exemplar_answers"),
                                      ("W2", "heldout_manifest"), ("Clen", "passive_records")])
def test_an_arm_refuses_to_run_without_an_input_it_reads(tmp_path, arm, flag):
    args = args_for(tmp_path, **{flag: None})
    with pytest.raises(ea.ArmError, match=f"arm {arm} needs --{flag.replace('_', '-')}"):
        ea.load_arm_inputs(args, arm, "owner-1")


def test_the_bare_arm_needs_nothing_and_e0_reads_neither_profile_nor_exemplars(tmp_path):
    none = SimpleNamespace(clen_seed=1)
    assert ea.load_arm_inputs(none, "Cø", "o") == ea.ArmInputs(clen_seed=1)
    args = args_for(tmp_path, profile=None, exemplar_bank=None)
    got = ea.load_arm_inputs(args, "E1", "owner-1")
    assert got.elicited is not None and got.profile is None and got.exemplars is None
    full = ea.load_arm_inputs(args_for(tmp_path), "E3", "owner-1")
    assert full.profile is not None and full.exemplars.ids == {"ex1", "ex2"}


def test_exemplars_are_refused_when_the_bank_holds_a_held_out_item(tmp_path):
    args = args_for(tmp_path)
    bank = json.loads(args.exemplar_bank.read_text())
    bank["vignettes"].append({"id": "h2", "scenario": "anything", "options": {"a": "x", "b": "y"}})
    args.exemplar_bank.write_text(json.dumps(bank))
    with pytest.raises(VignetteError, match="held-out test items"):
        ea.load_arm_inputs(args, "E3", "owner-1")


def test_build_arm_hides_elicited_records_from_the_arms_that_must_not_read_them(tmp_path):
    inputs = ea.load_arm_inputs(args_for(tmp_path), "E3", "owner-1")
    el = inputs.elicited
    w1 = {"w1_elicited_records_sha256": el.sha256}  # what `check_w1_adapter` returns (test_voice_w1.py)
    for arm in ("E0", "W1"):
        ctx = ea.build_arm(arm, FakeBase(), elicited=el, w1=w1)
        assert isinstance(ctx.service.frozen, ea.ArmFrozen) and ctx.service.frozen.blocks(next(iter(el.ids))) and ctx.service.frozen.blocks("aa" * 32)
        assert ctx.service.guidance is None and ctx.facts["elicited_visible"] is False
    for arm in ("E1", "E2", "E3", "W2"):
        ctx = ea.build_arm(arm, FakeBase(), elicited=el, profile=inputs.profile, exemplars=inputs.exemplars, w1=w1)
        assert not isinstance(ctx.service.frozen, ea.ArmFrozen) and ctx.facts["elicited_visible"] is True
    e1, e2, e3 = (ea.build_arm(a, FakeBase(), elicited=el, profile=inputs.profile, exemplars=inputs.exemplars) for a in ("E1", "E2", "E3"))
    assert e1.service.guidance is None
    assert e2.service.guidance.learner is not None and e2.service.guidance.exemplars is None
    assert e3.service.guidance.learner is not None and len(e3.service.guidance.exemplars.items) == 2
    assert e3.facts["profile_sha256"] == inputs.profile[1] and e3.facts["exemplar_set_sha256"] == inputs.exemplars.sha256 and e3.facts["exemplars"] == 2


def test_the_bare_arm_is_the_generator_alone_and_clen_wraps_the_database(tmp_path):
    inputs = ea.load_arm_inputs(args_for(tmp_path), "E3", "owner-1")
    base = FakeBase()
    bare = ea.build_arm("Cø", base, elicited=None)
    assert bare.service is base and bare.generator == "gen" and not bare.facts["elicited_visible"]
    clen = ea.build_arm("Clen", base, elicited=inputs.elicited, passive=pool())
    assert isinstance(clen.service.database, ea.ArmDatabase) and clen.plan is not None and clen.service.guidance is None
    assert isinstance(clen.service.frozen, ea.ArmFrozen)  # Clen is E0 plus passive text: the elicited Records stay hidden
    for arm, kw, why in (("E2", {}, "learned profile"), ("E3", {"profile": inputs.profile}, "exemplar decision pairs"),
                         ("Clen", {}, "--passive-records"), ("E1", None, "elicited Records")):
        with pytest.raises(ea.ArmError, match=why):
            ea.build_arm(arm, FakeBase(), elicited=inputs.elicited if kw is not None else None, **(kw or {}))
    with pytest.raises(ea.ArmError, match="unknown arm"):
        ea.build_arm("A3", FakeBase())


def test_the_as_of_must_follow_the_elicitation(tmp_path):
    inputs = ea.load_arm_inputs(args_for(tmp_path), "E1", "owner-1")
    ea.check_as_of(inputs, AS_OF)
    with pytest.raises(ea.ArmError, match="not after E"):
        ea.check_as_of(inputs, CLOSED)
    ea.check_as_of(ea.ArmInputs(), ELICIT_AT)  # Cø reads nothing: no constraint
