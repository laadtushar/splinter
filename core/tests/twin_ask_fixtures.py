"""Builders for the S1 tests: a fake Anthropic client, a stub expander, Supabase-style JWTs and an app."""

from __future__ import annotations

import json
import time
import uuid
from types import SimpleNamespace

from splinter.twin.config import OwnerConfig
from twin_fixtures import CONFIG_DIR, OWNER_A

JWT_SECRET = "unit-test-signing-secret-not-real-0123456789"  # synthetic; signs only test tokens


def config(owner_id: str = OWNER_A) -> OwnerConfig:
    return OwnerConfig.load(owner_id, config_dir=CONFIG_DIR)


def token(secret: str = JWT_SECRET, *, owner_id: str | None = OWNER_A, grant_id: str | None = None, role: str = "authenticated",
          aud: str = "authenticated", exp_in: int = 3600) -> str:
    import jwt

    meta = {k: v for k, v in (("owner_id", owner_id), ("grant_id", grant_id)) if v}
    return jwt.encode({"aud": aud, "role": role, "sub": str(uuid.uuid4()), "exp": int(time.time()) + exp_in,
                       "app_metadata": meta}, secret, algorithm="HS256")


def bearer(**kw) -> dict:
    return {"Authorization": f"Bearer {token(**kw)}"}


class StubExpander:
    """Maps a query to fixed English search words; records what it was asked."""

    def __init__(self, mapping: dict[str, str] | None = None):
        from splinter.twin.expand import Expansion

        self.mapping, self.calls, self._cls = mapping or {}, [], Expansion

    def expand(self, query: str):
        self.calls.append(query)
        return self._cls(self.mapping.get(query, ""))


def _response(text: str, *, usage: dict, stop_reason: str = "end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason,
                           usage=SimpleNamespace(**usage))


def _usage(i: int, o: int) -> dict:
    return dict(input_tokens=i, cache_read_input_tokens=0, cache_creation_input_tokens=0, output_tokens=o)


def contract(reply: str, claims=(), commitments=()) -> dict:
    """A generation answer: claims are (text, [labels])."""
    return {"reply_text": reply, "factual_claims": [{"text": t, "record_ids": list(ids)} for t, ids in claims],
            "commitments": list(commitments)}


def evidence_labels(kw: dict) -> dict[str, str]:
    """{label: line text} from the evidence block of a generation request (what the model was shown)."""
    import re

    last = kw["messages"][-1]["content"]
    return {m.group(1): m.group(2) for m in re.finditer(r"^\[(R\d+)\] (.*)$", last, re.M)}


class FakeAnthropic:
    """`client.messages.create(**kw)`: answers by what was asked, records every call, never touches the network.

    A request with `output_config` is structured: its schema says which of generation, claim check or claim
    extraction it is. Anything else is the Haiku query expansion.
      gen:       dict | str | callable(kw) -> dict | str, or a list of them used in order (the last repeats).
                 A str is returned verbatim (so tests can send invalid output).
      judge:     callable(claim_text, cited_lines) -> 'supported' | 'unsupported' | 'contradicted'
      extracted: claims the extractor reports as untagged
      sensitive: callable(reply_text) -> the sensitive-detail check's answer (default: never); `check_usage` is its usage
      question:  memory-QA question drafting (`eval.questions`): dict | str | callable(kw) -> dict | str
                 (a str is returned verbatim); `question_usage` its usage; `model` is echoed as the served model
      topic:     own-writing topic drafting (`eval.questions`, the topic kind), as `question`; same usage
    """

    def __init__(self, *, expansion: str = "dentist appointment thursday", reply: str = "synthetic reply", gen=None,
                 judge=None, extracted=(), gen_usage: dict | None = None, exp_usage: dict | None = None,
                 check_usage: dict | None = None, extract_usage: dict | None = None, question=None,
                 question_usage: dict | None = None, topic=None, sensitive=None):
        self.calls: list[dict] = []
        self.expansion, self.reply = expansion, reply
        self.gen = gen if gen is not None else contract(reply)
        self.judge = judge or (lambda claim, lines: "supported")
        self.extracted = list(extracted)
        self.sensitive = sensitive or (lambda reply: False)
        self.gen_usage = gen_usage or dict(input_tokens=1000, cache_read_input_tokens=4000, cache_creation_input_tokens=500, output_tokens=200)
        self.exp_usage = exp_usage or _usage(100, 20)
        self.check_usage = check_usage or _usage(300, 30)
        self.extract_usage = extract_usage or _usage(200, 25)
        self.question = question if question is not None else {"question": "synthetic question", "answerable": True}
        self.question_usage = question_usage or _usage(400, 60)
        self.topic = topic if topic is not None else {"topic": "a synthetic subject", "usable": True}
        self._n_gen = 0
        self.messages = SimpleNamespace(create=self._create)

    def of(self, kind: str) -> list[dict]:
        """The recorded calls of one kind: generation, claim_check, sensitive_check, extraction or expansion."""
        return [c for c in self.calls if self._kind(c) == kind]

    @staticmethod
    def _kind(kw: dict) -> str:
        props = kw.get("output_config", {}).get("format", {}).get("schema", {}).get("properties", {})
        return ("generation" if "reply_text" in props else "sensitive_check" if "sensitive" in props else "claim_check" if "verdicts" in props
                else "extraction" if "untagged_claims" in props or "claims" in props else "question" if "question" in props
                else "topic" if "topic" in props else "expansion")

    def _create(self, **kw):
        self.calls.append(kw)
        kind = self._kind(kw)
        if kind == "expansion":
            return _response(self.expansion, usage=self.exp_usage)
        if kind in ("question", "topic"):
            spec = self.question if kind == "question" else self.topic
            item = spec(kw) if callable(spec) else spec
            r = _response(item if isinstance(item, str) else json.dumps(item), usage=self.question_usage)
            r.model = kw.get("model")
            return r
        if kind == "generation":
            script = self.gen if isinstance(self.gen, list) else [self.gen]
            item = script[min(self._n_gen, len(script) - 1)]
            self._n_gen += 1
            item = item(kw) if callable(item) else item
            return _response(item if isinstance(item, str) else json.dumps(item), usage=self.gen_usage)
        if kind == "sensitive_check":
            reply = kw["messages"][0]["content"].partition("Reply:\n")[2]
            return _response(json.dumps({"sensitive": self.sensitive(reply)}), usage=self.check_usage)
        if kind == "claim_check":
            import re

            blocks = re.split(r"\n\n(?=Claim \d+: )", kw["messages"][0]["content"])
            verdicts = []
            for n, b in enumerate(blocks):
                claim, _, lines = b.partition("\nCited messages:\n")
                verdicts.append({"claim": n, "verdict": self.judge(claim.split(": ", 1)[1], lines.splitlines())})
            return _response(json.dumps({"verdicts": verdicts}), usage=self.check_usage)
        key = "claims" if "claims" in kw["output_config"]["format"]["schema"]["properties"] else "untagged_claims"  # H2a's extractor, or the live one
        return _response(json.dumps({key: self.extracted}), usage=self.extract_usage)
