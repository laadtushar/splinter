"""Judge sensitive content in context, in place of the word list when given (FR-2.3, FR-2.4).

Most sensitive messages in a chat carry no sensitive word: a short reply ("haan wahi",
"kab se?") is sensitive because of the thread it answers. Measured on seven real chats
(docs/RESEARCH_LOG.md, 2026-12-06), the word list in `sensitive.py` caught about 18% of the
messages two Claude models agreed were sensitive, and flagging the messages around each word
hit still missed about half. A 4B local model judging one message at a time caught about
55% but most of its flags were wrong, and the same model given the earlier messages flagged
a quarter of all messages. So the context judge is injected: `process` calls whatever Judge
it is given, and `claude_judge` is the one that measured well.

A Judge sees only what survives Privacy's earlier steps: Counterparts without Consent are
already dropped, credentials are dropped, and names, phones and emails are already replaced
by Pseudonyms or placeholders. Speakers appear as "owner" or a Pseudonym.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Sequence
from typing import Any

from .sensitive import KINDS_ORDER, Kind

Turn = tuple[str, str]
"""(speaker, text) for one message, speaker being "owner" or a Pseudonym."""

Judge = Callable[[Sequence[Turn]], list[tuple[Kind, ...]]]
"""Given one thread's messages in order, the sensitive kinds of each (same length; empty
tuple for a message that is not sensitive)."""

KINDS = KINDS_ORDER

SYSTEM = """You label a private chat between friends (often Hinglish: Hindi and English in Latin script) for a privacy filter.
A message is SENSITIVE if it reveals, about the writer or anyone else:
- health: illness, injury, symptoms, doctors, hospitals, medicine, therapy, mental health (anxiety, depression, stress breakdowns), pregnancy
- vice: alcohol or getting drunk, drugs or weed, smoking, gambling or betting, porn
- intimate: dating, dating apps, crushes, romantic or sexual relationships, breakups, sex, flirting
- secret: something told in confidence, or that the writer asks not to be shared
Judge each message in the context of the surrounding messages: a short reply like "haan wahi" is sensitive if it confirms a sensitive fact. Ordinary plans, work, food, jokes, banter, greetings and logistics are not sensitive. Mild slang or swearing alone is not sensitive.
Return only the sensitive messages, by their number, with every kind that applies."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"sensitive": {"type": "array", "items": {
        "type": "object",
        "properties": {"i": {"type": "integer"},
                       "kinds": {"type": "array", "items": {"type": "string", "enum": list(KINDS)}}},
        "required": ["i", "kinds"], "additionalProperties": False}}},
    "required": ["sensitive"], "additionalProperties": False,
}


def claude_judge(client: Any, *, model: str = "claude-opus-5-5", chunk: int = 50,
                 before: int = 10, after: int = 5, max_chars: int = 1500, workers: int = 1) -> Judge:
    """A Judge backed by the Claude API. `client` is an `anthropic.Anthropic()`; passing one
    is the Owner's choice to send these (already pseudonymised) messages to Anthropic.

    The thread is labelled `chunk` messages per request, each request also showing `before`
    earlier and `after` later messages marked as context only. Requests are independent, so
    `workers` of them run at once; a long chat otherwise takes one request time per 50
    messages. A request that does not end normally raises, so a failed call never passes as
    "nothing sensitive"."""

    def label(turns: Sequence[Turn], start: int) -> dict[int, tuple[Kind, ...]]:
        end = min(len(turns), start + chunk)
        lines = []
        for j in range(max(0, start - before), min(len(turns), end + after)):
            tag = "" if start <= j < end else " (context only, do not label)"
            speaker, text = turns[j]
            lines.append(f"[{j}] {speaker}{tag}: {text[:max_chars]}")
        body = f"Label messages {start} to {end - 1}.\n\n" + "\n".join(lines)
        r = client.messages.create(
            model=model, max_tokens=16000, system=SYSTEM,
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": body}])
        if r.stop_reason != "end_turn":
            raise RuntimeError(f"judge request for messages {start}-{end - 1} stopped: {r.stop_reason}")
        text = next(b.text for b in r.content if b.type == "text")
        return {item["i"]: tuple(k for k in KINDS if k in item["kinds"])
                for item in json.loads(text)["sensitive"] if start <= item["i"] < end}

    def judge(turns: Sequence[Turn]) -> list[tuple[Kind, ...]]:
        out: list[tuple[Kind, ...]] = [() for _ in turns]
        starts = range(0, len(turns), chunk)
        if workers > 1 and len(starts) > 1:
            with ThreadPoolExecutor(min(workers, len(starts))) as pool:
                labelled = list(pool.map(lambda s: label(turns, s), starts))
        else:
            labelled = [label(turns, s) for s in starts]
        for found in labelled:
            for i, kinds in found.items():
                out[i] = kinds
        return out

    return judge
