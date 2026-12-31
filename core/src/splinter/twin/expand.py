"""Query expansion (spec §6 step 5; Haiku 5.5): toward English with the shipped prompt.

Messages are romanised Hinglish and English, the corpus likewise, so a paraphrase in one spelling
misses the other lexically. Expansion adds English (and romanised) search words; it never emits
Devanagari, which the `simple` FTS and the trigram leg could not match against such Records. The prompt
is a template (`templates/expand.txt`), so an Owner's language pack replaces it, and then nothing is deleted
from the words: that person's Records may be in any script. The interface is small so tests inject a stub:
`expand(query) -> Expansion`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from .paid import send
from .pricing import Usage
from .prompts import BundledPromptTemplates

HAIKU_MODEL = "claude-haiku-5-5"
_DEVANAGARI = re.compile("[\u0900-\u097f\ua8e0-\ua8ff]")  # Devanagari and Devanagari Extended

SYSTEM = BundledPromptTemplates().get("", "expand").text.strip()  # what a language pack replaces with its own `expand.txt`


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
    """`client` is an `anthropic.Anthropic()`, injected so tests pass a fake and no key is read here. `prompt` is the Owner's `expand` template."""

    def __init__(self, client: Any, prompt: str = SYSTEM, *, model: str = HAIKU_MODEL, max_tokens: int = 1024):  # Haiku 5.5 thinks by default and thinking counts toward the cap (RESEARCH_LOG, S2)
        self.client, self.system, self.model, self.max_tokens = client, prompt.strip(), model, max_tokens

    def expand(self, query: str) -> Expansion:
        r = send(self.client, what="query expansion", model=self.model, max_tokens=self.max_tokens, system=self.system,
                 messages=[{"role": "user", "content": query}])
        text = next((b.text for b in r.content if getattr(b, "type", "") == "text"), "")
        return Expansion(clean_expansion(text) if self.system == SYSTEM else " ".join(text.split()), Usage.from_api(r.usage), self.model)
