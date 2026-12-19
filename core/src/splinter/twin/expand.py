"""Query expansion toward English (spec §6 step 5; Haiku 5.5).

Messages are romanised Hinglish and English, the corpus likewise, so a paraphrase in one spelling
misses the other lexically. Expansion adds English (and romanised) search words; it never emits
Devanagari, which the `simple` FTS and the trigram leg could not match against the Records. The
interface is small so tests inject a stub: `expand(query) -> Expansion`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from .errors import UpstreamError
from .pricing import Usage

HAIKU_MODEL = "claude-haiku-5-5"
_DEVANAGARI = re.compile("[\u0900-\u097f\ua8e0-\ua8ff]")  # Devanagari and Devanagari Extended

SYSTEM = (
    "You write search words for a chat-message archive. The user's question may be in English or in romanised Hindi "
    "(Hinglish). Reply with one line of 8 to 20 space-separated search words: the key nouns, verbs and names in the "
    "question, their English translations, and common romanised spellings. Use only Latin letters. Never write "
    "Devanagari script. No sentences, no punctuation, no explanation."
)


@dataclass(frozen=True)
class Expansion:
    text: str
    usage: Usage = Usage()
    model: str = ""


class QueryExpander(Protocol):
    def expand(self, query: str) -> Expansion: ...


def clean_expansion(text: str) -> str:
    """Remove any Devanagari the model emitted despite the instruction, and collapse whitespace."""
    return re.sub(r"\s+", " ", _DEVANAGARI.sub(" ", text)).strip()


class HaikuQueryExpander:
    """`client` is an `anthropic.Anthropic()`, injected so tests pass a fake and no key is read here."""

    def __init__(self, client: Any, *, model: str = HAIKU_MODEL, max_tokens: int = 1024):  # Haiku 5.5 thinks by default and thinking counts toward the cap (RESEARCH_LOG, S2)
        self.client, self.model, self.max_tokens = client, model, max_tokens

    def expand(self, query: str) -> Expansion:
        try:
            r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=SYSTEM,
                                            messages=[{"role": "user", "content": query}])
        except Exception as e:  # SDK errors can echo request details; keep only the type
            raise UpstreamError(f"query expansion failed: {type(e).__name__}") from None
        text = next((b.text for b in r.content if getattr(b, "type", "") == "text"), "")
        return Expansion(clean_expansion(text), Usage.from_api(r.usage), self.model)
