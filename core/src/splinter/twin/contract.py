"""The reply contract (spec S2): what generation returns, and its validation.

    {reply_text, factual_claims: [{text, record_ids: [label...]}], commitments: [text...]}

`record_ids` are the labels (R1, R2, ...) the evidence block gave each Record this turn, not the
Records' hash ids: they are short, and a label the evidence never had is how a made-up citation is
caught. The labels map back to Record ids in `prompts.render_evidence`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import UpstreamError

REPLY_SCHEMA = {
    "type": "object",
    "properties": {
        "reply_text": {"type": "string"},
        "factual_claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "record_ids": {"type": "array", "items": {"type": "string"}}},
                "required": ["text", "record_ids"],
                "additionalProperties": False,
            },
        },
        "commitments": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["reply_text", "factual_claims", "commitments"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Claim:
    text: str
    record_ids: tuple[str, ...]  # evidence labels as the model wrote them


@dataclass(frozen=True)
class ReplyContract:
    reply_text: str
    claims: tuple[Claim, ...] = ()
    commitments: tuple[str, ...] = ()


def _strings(value, what: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise UpstreamError(f"generation returned invalid structured output ({what})")
    return value


def parse_contract(obj: object) -> ReplyContract:
    """Validate a parsed JSON object against `REPLY_SCHEMA`; anything else is a failed generation."""
    bad = UpstreamError("generation returned invalid structured output")
    if not isinstance(obj, dict) or set(obj) != set(REPLY_SCHEMA["required"]):
        raise bad
    reply = obj["reply_text"]
    if not isinstance(reply, str) or not reply.strip():
        raise bad
    claims = obj["factual_claims"]
    if not isinstance(claims, list):
        raise bad
    parsed = []
    for c in claims:
        if not isinstance(c, dict) or set(c) != {"text", "record_ids"} or not isinstance(c["text"], str) or not c["text"].strip():
            raise bad
        parsed.append(Claim(c["text"].strip(), tuple(dict.fromkeys(_strings(c["record_ids"], "record_ids")))))
    commitments = [t.strip() for t in _strings(obj["commitments"], "commitments") if t.strip()]
    return ReplyContract(reply.strip(), tuple(parsed), tuple(commitments))
