"""The injected model call for learners: `LLM = (system, user) -> text`.

Summarising a profile is cheap work, so the default is the smallest current Claude model,
not the Opus/Fable tier the privacy judges use (docs/RESEARCH_LOG.md: judges at about $0.20
per 1,000 messages; no other module has a cheap-model rule yet). `CachedLLM` memoises by a
hash of (system, user), the same input giving the same answer; a re-run of an unchanged
profile costs nothing. The cache is any MutableMapping, so a caller can persist it."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, MutableMapping
from typing import Any

LLM = Callable[[str, str], str]
DEFAULT_MODEL = "claude-haiku-5-5"


def claude_llm(client: Any, *, model: str = DEFAULT_MODEL, max_tokens: int = 8000) -> LLM:
    """An LLM backed by the Claude API. `client` is an `anthropic.Anthropic()`; passing one is
    the Owner's choice to send these (already pseudonymised) texts to Anthropic. A request
    that does not end normally raises, so truncated JSON never passes as a profile."""

    def call(system: str, user: str) -> str:
        r = client.messages.create(model=model, max_tokens=max_tokens, system=system,
                                   messages=[{"role": "user", "content": user}])
        if r.stop_reason != "end_turn":
            raise RuntimeError(f"profile request stopped: {r.stop_reason}")
        return next(b.text for b in r.content if b.type == "text")

    return call


class CachedLLM:
    def __init__(self, llm: LLM, cache: MutableMapping[str, str] | None = None) -> None:
        self._llm = llm
        self.cache: MutableMapping[str, str] = {} if cache is None else cache
        self.calls = 0

    def __call__(self, system: str, user: str) -> str:
        key = hashlib.sha256(f"{system}\x1f{user}".encode()).hexdigest()
        if key not in self.cache:
            self.calls += 1
            self.cache[key] = self._llm(system, user)
        return self.cache[key]
