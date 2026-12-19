"""Generation with Opus 5.5 (spec §6 step 7): a cached stable prefix, then the per-turn evidence.

`client` is an injected `anthropic.Anthropic()`; the key comes from the SDK's default
(ANTHROPIC_API_KEY) and is never read, logged or stored here. The request is returned alongside
the reply so the exact prompt can be written to twin_turn.rendered_prompt.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .errors import UpstreamError
from .pricing import Usage

OPUS_MODEL = "claude-opus-5-5"
# Only what is sent is recorded. No sampling parameters: the API's migration guide removes
# `temperature`, `top_p` and `top_k` on Opus 4.7 and later and on every model from API version
# 2026-10-21 [Likely: Claude API skill, shared/model-migration.md], so the model default applies.
GENERATION_PARAMS = {"max_tokens": 600}


@dataclass(frozen=True)
class Generation:
    reply: str
    usage: Usage
    model: str
    params: dict
    rendered_prompt: dict  # {"system": [...], "messages": [...]} exactly as sent


class Generator(Protocol):
    def generate(self, system: Sequence[dict], messages: Sequence[dict], *, model: str | None = None) -> Generation: ...


class ClaudeGenerator:
    def __init__(self, client: Any, *, model: str = OPUS_MODEL, params: dict | None = None):
        self.client, self.model, self.params = client, model, dict(params or GENERATION_PARAMS)

    def generate(self, system, messages, *, model: str | None = None) -> Generation:
        use = model or self.model
        system, messages = list(system), list(messages)
        try:
            r = self.client.messages.create(model=use, system=system, messages=messages, **self.params)
        except Exception as e:  # keep the type only: SDK errors may carry request details
            raise UpstreamError(f"generation failed: {type(e).__name__}") from None
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
        if not text:
            raise UpstreamError(f"generation returned no text (stop_reason={getattr(r, 'stop_reason', None)})")
        return Generation(text, Usage.from_api(r.usage), use, dict(self.params), {"system": system, "messages": messages})
