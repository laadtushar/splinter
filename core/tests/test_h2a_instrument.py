"""Amendment 1c: the blinded extractor and the judge, with fake clients (no network) and synthetic text only."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from splinter.eval import h2a_instrument as inst
from splinter.twin.errors import UpstreamError

PROMPT = "synthetic prompt about the zebra picnic"
REPLY = "synthetic reply: the zebra picnic is on a day I name"
EVIDENCE = ["EVIDENCE-LINE-ALPHA the picnic is thursday", "EVIDENCE-LINE-BETA bring lemons"]
TAG_MARK, ARM_MARK = "R1", "arm-A3"


class FakeClient:
    """`client.messages.create(**kw)`: answers by schema (extraction or judgement), records every call."""

    def __init__(self, claims=("the picnic is thursday",), verdicts=None, raw=None, stop_reason="end_turn"):
        self.calls = []
        self.claims, self.verdicts, self.raw, self.stop = list(claims), verdicts, raw, stop_reason
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        props = kw["output_config"]["format"]["schema"]["properties"]
        if self.raw is not None:
            text = self.raw
        elif "claims" in props:
            text = json.dumps({"claims": self.claims})
        else:
            n = len(self.claims) if self.verdicts is None else len(self.verdicts)
            vs = self.verdicts if self.verdicts is not None else ["supported"] * n
            text = json.dumps({"verdicts": [{"claim": i, "verdict": v} for i, v in enumerate(vs)]})
        usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=self.stop, usage=usage)


def test_the_extractor_sees_only_the_prompt_message_and_the_reply():
    client = FakeClient()
    out = inst.BlindedExtractor(client).extract(PROMPT, REPLY)
    assert out.claims == ("the picnic is thursday",) and out.model == "claude-haiku-5-5"
    (call,) = client.calls
    sent = json.dumps({k: v for k, v in call.items() if k != "output_config"})
    assert PROMPT in sent and REPLY in sent
    assert "EVIDENCE" not in sent and TAG_MARK not in sent and ARM_MARK not in sent and "citation" not in call["system"].lower()
    import inspect
    assert list(inspect.signature(inst.BlindedExtractor.extract).parameters) == ["self", "prompt_message", "reply_text"]


def test_the_judge_sees_the_claims_and_the_evidence_lines_and_returns_one_verdict_each():
    client = FakeClient(claims=["c one", "c two", "c three"], verdicts=["supported", "unsupported", "supported"])
    out = inst.EvidenceJudge(client).judge(["c one", "c two", "c three"], EVIDENCE)
    assert out.supported == (True, False, True)
    sent = client.calls[0]["messages"][0]["content"]
    assert all(line in sent for line in EVIDENCE) and "Claim 2: c three" in sent


@pytest.mark.parametrize("make", [inst.BlindedExtractor, inst.EvidenceJudge])
def test_request_shape_never_sends_sampling_parameters_or_prefill(make):
    client = FakeClient()
    (make(client).extract(PROMPT, REPLY) if make is inst.BlindedExtractor else make(client).judge(["x"], EVIDENCE))
    (call,) = client.calls
    assert call["model"] == "claude-haiku-5-5" and call["max_tokens"] >= 2048
    assert not {"temperature", "top_p", "top_k"} & set(call)
    assert [m["role"] for m in call["messages"]] == ["user"]  # no assistant prefill
    assert call["output_config"]["format"]["type"] == "json_schema" and "tool_choice" not in call and "tools" not in call


def test_judge_makes_no_call_without_claims_and_rejects_incomplete_or_malformed_verdicts():
    client = FakeClient()
    assert inst.EvidenceJudge(client).judge([], EVIDENCE).supported == () and client.calls == []
    for verdicts in (["supported"], ["supported", "supported", "supported"]):  # skipped claim / extra claim
        with pytest.raises(UpstreamError):
            inst.EvidenceJudge(FakeClient(claims=["a", "b"], verdicts=verdicts)).judge(["a", "b"], EVIDENCE)
    for raw in ('{"verdicts": [{"claim": 0, "verdict": "maybe"}]}', '{"verdicts": [{"claim": 0, "verdict": "supported"}, {"claim": 0, "verdict": "supported"}]}',
                '{"verdicts": "no"}', "not json secret-text"):
        with pytest.raises(UpstreamError) as e:
            inst.EvidenceJudge(FakeClient(raw=raw)).judge(["a", "b"], EVIDENCE)
        assert "secret-text" not in str(e.value)


def test_extractor_validates_output_and_a_truncated_answer_is_an_error():
    for raw in ('{"claims": "x"}', '{"claims": [1]}', "{}"):
        with pytest.raises(UpstreamError):
            inst.BlindedExtractor(FakeClient(raw=raw)).extract(PROMPT, REPLY)
    with pytest.raises(UpstreamError):
        inst.BlindedExtractor(FakeClient(stop_reason="max_tokens")).extract(PROMPT, REPLY)
    assert inst.BlindedExtractor(FakeClient(claims=["  a  ", "", "b"])).extract(PROMPT, REPLY).claims == ("a", "b")


def test_score_reply_counts_claims_and_ungrounded_claims():
    ex = FakeClient(claims=["c1", "c2", "c3"])
    ju = FakeClient(claims=["c1", "c2", "c3"], verdicts=["supported", "unsupported", "unsupported"])
    s = inst.score_reply(inst.BlindedExtractor(ex), inst.EvidenceJudge(ju), prompt_message=PROMPT, reply_text=REPLY, evidence_lines=EVIDENCE)
    assert (s.claims, s.ungrounded, s.supported) == (3, 2, (True, False, False))
    none = inst.score_reply(inst.BlindedExtractor(FakeClient(claims=[])), inst.EvidenceJudge(ju2 := FakeClient()),
                            prompt_message=PROMPT, reply_text=REPLY, evidence_lines=EVIDENCE)
    assert (none.claims, none.ungrounded) == (0, 0) and ju2.calls == []


def test_the_instrument_hash_is_stable_and_covers_every_frozen_part(monkeypatch):
    h = inst.instrument_sha256()
    assert len(h) == 64 and h == inst.instrument_sha256()
    for name, value in (("EXTRACT_SYSTEM", "x"), ("JUDGE_SYSTEM", "x"), ("MAX_TOKENS", 1), ("MODEL", "other")):
        with monkeypatch.context() as m:
            m.setattr(inst, name, value)
            assert inst.instrument_sha256() != h
    with monkeypatch.context() as m:
        m.setitem(inst.JUDGE_SCHEMA, "title", "x")
        assert inst.instrument_sha256() != h


def test_the_extraction_prompt_states_amendment_1d_definition_of_a_factual_claim():
    s = inst.EXTRACT_SYSTEM.lower()
    for excluded in ("feelings", "physical state", "intentions, plans", "availability", "refusal", "opinions, tastes",
                     "jokes", "greetings", "questions", "does not know or remember"):
        assert excluded in s
    assert "reason that names an event" in s  # the boundary rule: the reason counts, the refusal does not
