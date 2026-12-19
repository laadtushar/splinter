"""Generation with Opus 5.5 (spec §6 step 7): a cached stable prefix, then the per-turn evidence.
The answer is structured (`contract.REPLY_SCHEMA`) and validated; invalid output is an `UpstreamError`.

`client` is an injected `anthropic.Anthropic()`; the key comes from the SDK's default
(ANTHROPIC_API_KEY) and is never read, logged or stored here. The request is returned alongside
the reply so the exact prompt can be written to twin_turn.rendered_prompt.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .contract import REPLY_SCHEMA, ReplyContract, parse_contract
from .pricing import Usage
from .structured import create_structured, json_format

OPUS_MODEL = "claude-opus-5-5"
# Only what is sent is recorded. No sampling parameters: the API's migration guide removes
# `temperature`, `top_p` and `top_k` on Opus 4.7 and later and on every model from API version
# 2026-10-21 [Likely: Claude API skill, shared/model-migration.md], so the model default applies.
# `max_tokens` is headroom, not a length limit (the prompt sets reply length): Opus 5.5 thinks
# adaptively and cannot turn it off, thinking counts toward the cap, and a cap reached before the
# JSON closes is a failed turn. Only tokens actually produced are billed.
GENERATION_PARAMS = {"max_tokens": 4096, "output_config": json_format(REPLY_SCHEMA)}


@dataclass(frozen=True)
class Generation:
    contract: ReplyContract
    usage: Usage
    model: str
    params: dict
    rendered_prompt: dict  # {"system": [...], "messages": [...]} exactly as sent

    @property
    def reply(self) -> str:
        return self.contract.reply_text


class Generator(Protocol):
    def generate(self, system: Sequence[dict], messages: Sequence[dict], *, model: str | None = None) -> Generation: ...


class ClaudeGenerator:
    def __init__(self, client: Any, *, model: str = OPUS_MODEL, params: dict | None = None):
        self.client, self.model, self.params = client, model, dict(params or GENERATION_PARAMS)

    def generate(self, system, messages, *, model: str | None = None) -> Generation:
        use = model or self.model
        system, messages = list(system), list(messages)
        obj, usage = create_structured(self.client, model=use, system=system, messages=messages, params=self.params,
                                       what="generation")
        return Generation(parse_contract(obj), usage, use, dict(self.params), {"system": system, "messages": messages})
