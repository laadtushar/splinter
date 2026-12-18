"""The learner seam (ADR 0006): every adapter satisfies this contract. Two adapters run it:
the learned profile and a dummy few-shot adapter, so the seam is real, not hypothetical."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from splinter.learners import Evidence, Grant, Guidance, Learner, LearnedProfile, Scope
from learner_fakes import FakeProfileLLM, FewShotDummy

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def ev(i: str, day: int, text: str, *, facets=("friends",), vault=False, kind="record") -> Evidence:
    return Evidence(i, T0 + timedelta(days=day), kind, text, Scope(frozenset(facets), vault))


def make_profile() -> Learner:
    return LearnedProfile(FakeProfileLLM())


ADAPTERS = {"profile": make_profile, "few_shot": FewShotDummy}


@pytest.fixture(params=sorted(ADAPTERS))
def learner(request) -> Learner:
    return ADAPTERS[request.param]()


NOW = T0 + timedelta(days=365)


def test_unknown_owner_gets_empty_guidance(learner):
    g = learner.guidance("nobody", NOW, None, "hi")
    assert isinstance(g, Guidance) and g.text == "" and g.cited == ()


def test_owner_sees_own_observations(learner):
    learner.observe("o1", [ev("r1", 1, "always splits the bill evenly")])
    assert learner.guidance("o1", NOW, None, "ctx").text != ""


def test_owners_are_isolated(learner):
    learner.observe("o1", [ev("r1", 1, "likes tea")])
    assert learner.guidance("o2", NOW, None, "ctx").text == ""


def test_as_of_hides_the_future(learner):
    learner.observe("o1", [ev("r1", 100, "likes tea")])
    assert learner.guidance("o1", T0 + timedelta(days=50), None, "ctx").text == ""


def test_vault_never_reaches_a_grant(learner):
    learner.observe("o1", [ev("r1", 1, "secret loan detail", vault=True), ev("r2", 2, "likes tea")])
    g = learner.guidance("o1", NOW, Grant("g1", frozenset({"friends"})), "ctx")
    assert "loan" not in g.text and "r1" not in g.cited


def test_out_of_scope_facet_never_reaches_a_grant(learner):
    learner.observe("o1", [ev("r1", 1, "office politics view", facets=("work",))])
    g = learner.guidance("o1", NOW, Grant("g1", frozenset({"friends"})), "ctx")
    assert "office" not in g.text and g.text == ""


def test_both_adapters_satisfy_the_protocol(learner):
    assert isinstance(learner, Learner)
