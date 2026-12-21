"""Behaviour guidance in the prompt (`twin.guidance`, Amendment 1g arms E2 and E3): the fixed template, what it carries, the
As-of rule, and the exemplar set's refusals of held-out items. Invented text only; no database."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

import pytest

from learner_fakes import FakeProfileLLM
from splinter.learners import Evidence, LearnedProfile, Scope
from splinter.twin import guidance as g
from splinter.twin.prompts import BundledPromptTemplates, system_blocks
from splinter.twin.vignettes import HeldOutSet, VignetteBank, VignetteError

from twin_ask_fixtures import config
from twin_fixtures import OWNER_A, OWNER_NAME

T0 = datetime(2027, 1, 20, tzinfo=timezone.utc)
AS_OF = datetime(2027, 2, 1, tzinfo=timezone.utc)
TEMPLATE = BundledPromptTemplates().get(OWNER_A, g.TEMPLATE_NAME)

BANK = VignetteBank.from_dict({"version": "ex-v1", "vignettes": [
    {"id": "ex1", "scenario": "A synthetic offer arrives for a pottery weekend.", "options": {"a": "go to the pottery weekend", "b": "stay home and read"}},
    {"id": "ex2", "scenario": "The synthetic bakery has one loaf left.", "options": {"a": "buy it", "b": "leave it for the next person"}},
]})


def event(vid, chosen, *, reason=None, at=T0, version="ex-v1"):
    ans = {"chosen": chosen, "rejected": "b" if chosen == "a" else "a", "vignette_version": version, "answered_at": at.isoformat()}
    return {"decision_prompt_id": vid, "decision_answer": ans | ({"reason": reason} if reason else {})}


HELDOUT = HeldOutSet.from_rows("ho-v1", [{"id": "h1", "scenario": "A held-out synthetic scenario about a ferry."}])


def exemplars():
    return g.ExemplarSet.build(BANK, [event("ex1", "a", reason="new things are worth a weekend"), event("ex2", "b", at=T0 + timedelta(days=1))],
                               heldout=HELDOUT)


# --- the template ----------------------------------------------------------------------------------------------------------

def test_the_template_is_one_fixed_file_with_its_sha256_and_both_sections():
    assert TEMPLATE.sha256 == hashlib.sha256(TEMPLATE.text.encode("utf-8")).hexdigest()
    assert "[[profile]]" in TEMPLATE.text and "[[exemplars]]" in TEMPLATE.text and "{owner_name}" in TEMPLATE.text


def test_a_section_with_nothing_in_it_is_left_out_whole():
    both = g.fill_guidance(TEMPLATE, "Sam", "Values:\n- quiet mornings", "- Situation: x Chose: 'a'. Rejected: 'b'.")
    only_profile = g.fill_guidance(TEMPLATE, "Sam", "Values:\n- quiet mornings", "")
    only_ex = g.fill_guidance(TEMPLATE, "Sam", "", "- Situation: x Chose: 'a'. Rejected: 'b'.")
    assert "<learned_profile>" in both and "<exemplar_decisions>" in both
    assert "<learned_profile>" in only_profile and "exemplar" not in only_profile
    assert "<exemplar_decisions>" in only_ex and "learned_profile" not in only_ex
    for text in (both, only_profile, only_ex):
        assert "[[" not in text and "{owner_name}" not in text and "{profile}" not in text and "{exemplars}" not in text
        assert text.startswith("Below is guidance on how Sam")


# --- the exemplar set ------------------------------------------------------------------------------------------------------

def test_an_exemplar_is_the_decision_pair_text_with_its_reason():
    ex = exemplars()
    assert [e.id for e in ex.items] == ["ex1", "ex2"] and ex.ids == {"ex1", "ex2"}
    text = ex.items[0].evidence().text
    assert "Situation: A synthetic offer arrives for a pottery weekend." in text
    assert "Chose: 'go to the pottery weekend'. Rejected: 'stay home and read'." in text and "Reason given: new things are worth a weekend." in text
    assert "Reason given" not in ex.items[1].evidence().text and len(ex.sha256) == 64


def test_the_set_refuses_a_held_out_bank_a_held_out_id_and_no_manifest():
    leaky = VignetteBank.from_dict({"version": "ex-v1", "vignettes": [
        {"id": "h1", "scenario": "anything", "options": {"a": "x", "b": "y"}}]})
    with pytest.raises(VignetteError, match="held-out test items"):
        g.ExemplarSet.build(leaky, [], heldout=HELDOUT)
    copy = VignetteBank.from_dict({"version": "ex-v1", "vignettes": [
        {"id": "other", "scenario": "A  HELD-OUT synthetic scenario about a ferry.", "options": {"a": "x", "b": "y"}}]})
    with pytest.raises(VignetteError, match="held-out test items"):  # the same scenario text, another id and spacing
        g.ExemplarSet.build(copy, [], heldout=HELDOUT)
    with pytest.raises(VignetteError, match="held-out vignette is never an exemplar"):
        g.ExemplarSet.build(BANK, [event("h1", "a")], heldout=HELDOUT)
    with pytest.raises(VignetteError, match="checked against the held-out manifest"):
        g.ExemplarSet.build(BANK, [event("ex1", "a")], heldout=None)
    assert g.ExemplarSet.build(BANK, [event("ex1", "a")], heldout=None, unchecked=True).ids == {"ex1"}  # on purpose, in tests


@pytest.mark.parametrize("bad, why", [
    (event("nope", "a"), "not a vignette of the exemplar bank"),
    (event("ex1", "a", version="ex-v0"), "another bank version"),
    (event("ex1", "c"), "'chosen'"),
    (event("ex1", "a", at=datetime(2027, 1, 20)), "time zone"),
    ({"decision_prompt_id": "ex1"}, "needs decision_prompt_id and decision_answer"),
])
def test_a_malformed_decision_is_refused(bad, why):
    with pytest.raises(VignetteError, match=why):
        g.ExemplarSet.build(BANK, [bad], heldout=HELDOUT)


def test_a_vignette_is_answered_once():
    with pytest.raises(VignetteError, match="answered once"):
        g.ExemplarSet.build(BANK, [event("ex1", "a"), event("ex1", "b")], heldout=HELDOUT)


# --- rendering for one turn ------------------------------------------------------------------------------------------------

def profile_learner():
    learner = LearnedProfile(FakeProfileLLM())
    learner.observe(OWNER_A, [Evidence("e1", T0, "record", "Asked what matters, I answered: quiet mornings.", Scope())])
    return learner


def render(inp, as_of=AS_OF):
    return inp.render(OWNER_A, as_of, "a question", TEMPLATE, "Sam")


def test_nothing_to_say_renders_nothing():
    assert render(g.GuidanceInput()) is None
    assert render(g.GuidanceInput(learner=LearnedProfile(FakeProfileLLM()))) is None  # a learner with no Evidence yet
    assert render(g.GuidanceInput(exemplars=exemplars()), as_of=T0) is None  # nothing answered strictly before the As-of date


def test_the_block_carries_the_profile_and_the_exemplars_answered_before_the_as_of_date():
    r = render(g.GuidanceInput(learner=profile_learner(), exemplars=exemplars()))
    assert "quiet mornings" in r.text and "<learned_profile>" in r.text and "pottery weekend" in r.text and "leave it for the next person" in r.text
    assert r.exemplar_ids == ("ex1", "ex2") and r.cited == ("e1",)
    assert r.template_sha256 == TEMPLATE.sha256 and r.text_sha256 == hashlib.sha256(r.text.encode()).hexdigest()
    assert r.facts() == {"template_sha256": TEMPLATE.sha256, "text_sha256": r.text_sha256, "profile_cited": 1, "exemplars": 2}
    early = render(g.GuidanceInput(exemplars=exemplars()), as_of=T0 + timedelta(hours=1))  # ex2 was answered a day later
    assert early.exemplar_ids == ("ex1",) and "bakery" not in early.text and "pottery" in early.text


def test_the_profile_uses_nothing_dated_after_the_as_of_date():
    assert render(g.GuidanceInput(learner=profile_learner()), as_of=T0 - timedelta(days=1)) is None


def test_the_params_always_name_the_guidance_when_one_is_configured():
    inp = g.GuidanceInput(exemplars=exemplars())
    used = render(inp)
    assert g.with_guidance_params({"a": 1}, None, None) == {"a": 1}  # no guidance configured: unchanged
    assert g.with_guidance_params({"a": 1}, inp, used)[g.PARAM_KEY] == used.facts()
    assert g.with_guidance_params({"a": 1}, inp, None)[g.PARAM_KEY] is None


def test_the_guidance_is_its_own_cached_system_block_between_the_brief_and_the_style():
    cfg = config()
    blocks = system_blocks(BundledPromptTemplates().get(OWNER_A, "system"), cfg, "STYLE", "BRIEF", "GUIDANCE")
    assert [b["text"] for b in blocks[1:]] == ["BRIEF", "GUIDANCE", "STYLE"] and all("cache_control" in b for b in blocks)
    assert [b["text"] for b in system_blocks(BundledPromptTemplates().get(OWNER_A, "system"), cfg, "STYLE")[1:]] == ["STYLE"]
    assert OWNER_NAME  # the Owner's name is filled by the service, from the config
