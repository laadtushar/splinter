"""Learned-profile adapter. Corpus from splinter.synthetic (invented people only)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from learner_fakes import FakeProfileLLM
from splinter import synthetic
from splinter.learners import CachedLLM, Evidence, Grant, LearnedProfile, Scope, claude_llm
from splinter.learners.feedback import decision_pair, judgement_rewrite

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
NOW = T0 + timedelta(days=2000)
FRIENDS = Grant("g-friends", frozenset({"friends"}))
WORK = Grant("g-work", frozenset({"work"}))


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> list[Evidence]:
    m = synthetic.generate(tmp_path_factory.mktemp("syn"), seed=3, counterparts=4, messages_per_chat=12)
    owner = m["owner"]["handle"]
    out = []
    for n, msg in enumerate(m["messages"]):
        if msg["author"] != owner:
            continue
        scope = Scope(frozenset({"work" if msg["employer"] else "friends"}), vault=msg["label"] in {"health", "secret", "vice"})
        out.append(Evidence(f"{msg['chat']}#{msg['index']}", T0 + timedelta(hours=n), "record", msg["text"], scope))
    return out


def test_citations_kept(corpus):
    p = LearnedProfile(FakeProfileLLM())
    p.observe("o1", corpus)
    stmts = p.statements("o1", NOW, None)
    ids = {e.id for e in corpus}
    assert stmts and all(s.cites and set(s.cites) <= ids for s in stmts)
    assert set(p.guidance("o1", NOW, None, "").cited) == {c for s in stmts for c in s.cites}


def test_invalid_citations_are_dropped():
    def llm(system, user):
        return json.dumps({"statements": [
            {"section": "values", "text": "ok", "cites": ["r1", "ghost"]},
            {"section": "values", "text": "uncited", "cites": ["ghost"]},
            {"section": "bogus", "text": "bad section", "cites": ["r1"]}]})
    p = LearnedProfile(llm)
    p.observe("o1", [Evidence("r1", T0, "record", "x", Scope(frozenset({"friends"})))])
    assert [(s.text, s.cites) for s in p.statements("o1", NOW, None)] == [("ok", ("r1",))]


def test_unusable_model_output_raises_and_keeps_state():
    good = FakeProfileLLM()
    p = LearnedProfile(lambda s, u: "not json" if "r2" in u else good(s, u))
    p.observe("o1", [Evidence("r1", T0, "record", "a", Scope(frozenset({"friends"})))])
    with pytest.raises(ValueError):
        p.observe("o1", [Evidence("r2", T0 + timedelta(days=1), "record", "b", Scope(frozenset({"friends"})))])
    assert len(p.statements("o1", NOW, None)) == 1


def test_incremental_update_shows_only_new_items_and_keeps_old():
    llm = FakeProfileLLM()
    p = LearnedProfile(llm)
    s = Scope(frozenset({"friends"}))
    p.observe("o1", [Evidence("r1", T0, "record", "first", s)])
    p.observe("o1", [judgement_rewrite("f1", T0 + timedelta(days=1), s, situation="reply to a late friend", draft="fine", rewrite="no worries, tell me when"),
                     decision_pair("d1", T0 + timedelta(days=2), s, situation="two invites", chosen="stay in", rejected="party", reason="tired")])
    assert [i["id"] for i in llm.requests[1]["new"]] == ["f1", "d1"]
    assert len(llm.requests[1]["current"]) == 1
    texts = [x.text for x in p.statements("o1", NOW, None)]
    assert len(texts) == 3 and any("changed it to" in t for t in texts) and any("Rejected" in t for t in texts)


def test_reobserving_known_evidence_makes_no_call():
    llm = FakeProfileLLM()
    p = LearnedProfile(llm)
    e = Evidence("r1", T0, "record", "x", Scope(frozenset({"friends"})))
    p.observe("o1", [e])
    p.observe("o1", [e])
    assert len(llm.requests) == 1


def test_as_of_uses_the_snapshot_that_existed_then():
    p = LearnedProfile(FakeProfileLLM())
    s = Scope(frozenset({"friends"}))
    p.observe("o1", [Evidence("r1", T0 + timedelta(days=1), "record", "early", s)])
    p.observe("o1", [Evidence("r2", T0 + timedelta(days=30), "record", "late", s)])
    mid = [x.text for x in p.statements("o1", T0 + timedelta(days=10), None)]
    assert mid == ["Tends to: early"]


def test_grant_scope_filtering(corpus):
    p = LearnedProfile(FakeProfileLLM())
    p.observe("o1", corpus)
    by_id = {e.id: e for e in corpus}
    for grant, facet in ((FRIENDS, "friends"), (WORK, "work")):
        g = p.guidance("o1", NOW, grant, "")
        assert g.cited, "fixture should give each grant something"
        assert all(not by_id[c].scope.vault and facet in by_id[c].scope.facets for c in g.cited)


def test_nothing_from_the_vault(corpus):
    p = LearnedProfile(FakeProfileLLM())
    p.observe("o1", corpus)
    vault = [e for e in corpus if e.scope.vault]
    assert vault, "synthetic seed should produce Vault lines"
    for grant in (FRIENDS, WORK):
        g = p.guidance("o1", NOW, grant, "")
        assert not set(g.cited) & {e.id for e in vault}
        assert not any(e.text in g.text for e in vault)
    assert {e.id for e in vault} <= set(p.guidance("o1", NOW, None, "").cited)  # the Owner still sees them


def test_statement_mixing_vault_and_facet_evidence_is_withheld():
    def llm(system, user):
        return json.dumps({"statements": [{"section": "habits", "text": "mixed", "cites": ["a", "b"]}]})
    p = LearnedProfile(llm)
    p.observe("o1", [Evidence("a", T0, "record", "x", Scope(frozenset({"friends"}))),
                     Evidence("b", T0, "record", "y", Scope(frozenset({"friends"}), vault=True))])
    assert p.guidance("o1", NOW, FRIENDS, "").text == ""
    assert "mixed" in p.guidance("o1", NOW, None, "").text


def test_determinism_with_the_fake_model(corpus):
    a, b = LearnedProfile(FakeProfileLLM()), LearnedProfile(FakeProfileLLM())
    a.observe("o1", corpus)
    b.observe("o1", list(reversed(corpus)))
    assert a.guidance("o1", NOW, FRIENDS, "") == b.guidance("o1", NOW, FRIENDS, "")
    assert a.guidance("o1", NOW, None, "").text == b.guidance("o1", NOW, None, "").text


def test_owners_keyed_separately(corpus):
    p = LearnedProfile(FakeProfileLLM())
    p.observe("o1", corpus[:3])
    p.observe("o2", corpus[3:6])
    assert not set(p.guidance("o1", NOW, None, "").cited) & set(p.guidance("o2", NOW, None, "").cited)


def test_cached_llm_calls_once_per_distinct_input():
    inner = FakeProfileLLM()
    c = CachedLLM(inner)
    s = Scope(frozenset({"friends"}))
    for _ in range(2):
        p = LearnedProfile(c)
        p.observe("o1", [Evidence("r1", T0, "record", "x", s)])
    assert c.calls == 1


def test_claude_llm_defaults_to_the_cheap_model_and_rejects_truncation():
    class R:
        def __init__(self, stop): self.stop_reason, self.content = stop, [type("B", (), {"type": "text", "text": "{}"})()]
    seen = {}
    class C:
        class messages:
            @staticmethod
            def create(**kw):
                seen.update(kw)
                return R(seen.get("stop", "end_turn"))
    assert claude_llm(C)("s", "u") == "{}" and seen["model"] == "claude-haiku-5-5"
    seen["stop"] = "max_tokens"
    with pytest.raises(RuntimeError):
        claude_llm(C)("s", "u")
