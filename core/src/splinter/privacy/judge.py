"""Judge sensitive content in context, in place of the word list when given (FR-2.3, FR-2.4).

Most sensitive messages in a chat carry no sensitive word: a short reply ("haan wahi",
"kab se?") is sensitive because of the thread it answers. Measured on seven real chats
(docs/RESEARCH_LOG.md, 2026-12-06), the word list in `sensitive.py` caught about 18% of the
messages two Claude models agreed were sensitive, and flagging the messages around each word
hit still missed about half. A 4B local model judging one message at a time caught about
55% but most of its flags were wrong, and the same model given the earlier messages flagged
a quarter of all messages. So the context judge is injected: `process` calls whatever Judge
it is given, and `claude_judge` is the one that measured well. `panel_judge` is the way the
reference labels themselves were made: two models each read every thread, a third settles
where they differ (docs/RESEARCH_LOG.md, 2026-12-18 and 2026-12-22).

A Judge sees only what survives Privacy's earlier steps: Counterparts without Consent are
already dropped, credentials are dropped, and names, phones and emails are already replaced
by Pseudonyms or placeholders. Speakers appear as "owner" or a Pseudonym.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..private_files import owner_only
from ..twin.pricing import PRICES_USD_PER_MTOK, Usage, cost_usd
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


MODEL = "claude-opus-5-5"
"""The model that produced the 2026-12-06 reference labels and the one `claude_judge` measured with."""

MAX_TOKENS = 16000

PANEL_MODELS = (MODEL, "claude-fable-5-2", "claude-sonnet-5-5")
"""`panel_judge`'s first, second and third model."""

THIRD_BEFORE, THIRD_AFTER = 6, 2
"""Context messages around the disputed ones the third model labels, as on 2026-12-18."""

# What `estimate_usd` assumes. None of it is a bound: `CappedClient` is what limits spend.
CHARS_PER_TOKEN = 3  # Hinglish in Latin script; Devanagari is nearer 1 character a token
OUTPUT_TOKENS_PER_REQUEST = 200  # thinking and the answer's frame
OUTPUT_TOKENS_PER_MESSAGE = 10  # and this much more for each message the request labels
ASSUMED_DISPUTED_RATE = 0.03  # share of messages the first two differ on; 2026-12-18's seven chats: about 0.025


def prompt_sha256() -> str:
    """sha256 of the judge's fixed prompt (system text and answer schema), so a run's report can say which prompt
    judged it without holding any of its text."""
    return hashlib.sha256((SYSTEM + "\n" + json.dumps(SCHEMA, sort_keys=True)).encode("utf-8")).hexdigest()


class CostCapReached(RuntimeError):
    """The next judge request could take total spend past the cap: it was not sent."""


class CappedClient:
    """Wraps an `anthropic.Anthropic()` so the judge's spend cannot pass `max_cost_usd` (fails closed).

    Before each request it adds the request's worst case (every character of system, messages and output
    config as one input token, plus `max_tokens` of output, the bound `eval/questions.py` uses) to the spend so
    far and to the worst case of requests still in flight; if that could pass the cap, it raises
    `CostCapReached` and sends nothing. After each request it adds the billed cost (`twin.pricing`). A model
    with no price is refused, since its spend cannot be capped. Safe for `claude_judge(workers > 1)`.

    `replies` names a JSON Lines file (mode 600) that lets a stopped run go on: every reply is appended as it
    arrives, as the request's sha256, its cost and, when it ended normally with a readable answer, that answer
    (message numbers and kinds, no message text). The same request again is answered from the file and not sent;
    a refused or cut-off one is sent again. The file's spend counts towards the cap, so the cap covers every run
    that shares the file."""

    def __init__(self, client: Any, *, max_cost_usd: float, replies: Path | None = None):
        if not (isinstance(max_cost_usd, (int, float)) and max_cost_usd > 0):
            raise ValueError("max_cost_usd must be a positive number")
        self._client, self.max_cost_usd = client, float(max_cost_usd)
        self.spent_usd, self.calls, self.reused = 0.0, 0, 0
        self._in_flight = 0.0
        self._replies, self._saved = replies, {}
        if replies is not None:
            self._load(replies)
        self._lock = threading.Lock()
        self.messages = self  # `client.messages.create(...)`, as the SDK spells it

    def _load(self, path: Path) -> None:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        with os.fdopen(fd, "r+", encoding="utf-8") as fh:
            owner_only(fh.fileno())
            text = fh.read()
            whole = text[:text.rfind("\n") + 1]
            if whole != text:  # a run killed while writing leaves half a line: drop it, so the next one starts clean
                fh.seek(0)
                fh.truncate()
                fh.write(whole)
        for line in whole.splitlines():
            row = json.loads(line)
            self.spent_usd, self.calls = round(self.spent_usd + row["usd"], 8), self.calls + 1
            if row["answer"] is not None:
                self._saved[row["request"]] = row["answer"]

    @staticmethod
    def _readable(r: Any) -> str | None:
        """The answer's text, or None for a reply that must be asked for again."""
        try:
            text = next(b.text for b in r.content if b.type == "text")
            [(item["i"], item["kinds"]) for item in json.loads(text)["sensitive"]]
        except (StopIteration, ValueError, KeyError, TypeError):
            return None
        return text if r.stop_reason == "end_turn" else None

    @staticmethod
    def request_chars(*, system: str = "", messages: Sequence[dict] = (), output_config: Any = None, **_: Any) -> int:
        """Every character a request sends: system, messages and output config."""
        def size(content: Any) -> int:  # a string, or a list of blocks (`twin.generate` sends its system prompt as one)
            return len(content) if isinstance(content, str) else len(json.dumps(content))

        return size(system) + sum(size(m.get("content")) for m in messages) + (size(output_config) if output_config is not None else 0)

    @staticmethod
    def worst_case_usd(model: str, *, max_tokens: int, system: str = "", messages: Sequence[dict] = (),
                       output_config: Any = None, **_: Any) -> float:
        p = PRICES_USD_PER_MTOK[model]
        chars = CappedClient.request_chars(system=system, messages=messages, output_config=output_config)
        return (chars + 64) * p.input_per_mtok / 1e6 + max_tokens * p.output_per_mtok / 1e6

    def create(self, **kw: Any) -> Any:
        model = kw.get("model")
        if model not in PRICES_USD_PER_MTOK:
            raise CostCapReached(f"no price for model {model}: its spend cannot be capped")
        request = hashlib.sha256(json.dumps(kw, sort_keys=True).encode("utf-8")).hexdigest()
        if request in self._saved:
            with self._lock:
                self.reused += 1
            return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=self._saved[request])])
        worst = self.worst_case_usd(**kw)
        with self._lock:
            if self.spent_usd + self._in_flight + worst > self.max_cost_usd:
                raise CostCapReached(f"spent ${self.spent_usd:.4f} of ${self.max_cost_usd:.2f}; the next request could "
                                     f"pass the cap (worst case ${worst:.4f}): not sent")
            self._in_flight += worst
        try:
            r = self._client.messages.create(**kw)
        finally:
            with self._lock:
                self._in_flight -= worst
        cost = cost_usd(model, Usage.from_api(getattr(r, "usage", None)))
        with self._lock:
            self.spent_usd = round(self.spent_usd + cost, 8)
            self.calls += 1
            if self._replies is not None:
                with self._replies.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"request": request, "usd": cost, "answer": self._readable(r)}) + "\n")
        return r


def _label_run(client: Any, model: str, turns: Sequence[Turn], start: int, end: int, *, before: int,
               after: int, max_chars: int) -> dict[int, tuple[Kind, ...]]:
    """One request: the kinds of the sensitive messages among `turns[start:end]`, showing `before` earlier and
    `after` later messages as context only. A request that does not end normally raises."""
    lines = []
    for j in range(max(0, start - before), min(len(turns), end + after)):
        tag = "" if start <= j < end else " (context only, do not label)"
        speaker, text = turns[j]
        lines.append(f"[{j}] {speaker}{tag}: {text[:max_chars]}")
    body = f"Label messages {start} to {end - 1}.\n\n" + "\n".join(lines)
    r = client.messages.create(
        model=model, max_tokens=MAX_TOKENS, system=SYSTEM,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": body}])
    if r.stop_reason != "end_turn":
        raise RuntimeError(f"judge request for messages {start}-{end - 1} stopped: {r.stop_reason}")
    text = next(b.text for b in r.content if b.type == "text")
    return {item["i"]: tuple(k for k in KINDS if k in item["kinds"])
            for item in json.loads(text)["sensitive"] if start <= item["i"] < end}


def _label_runs(client: Any, model: str, turns: Sequence[Turn], runs: Sequence[tuple[int, int]], *, workers: int,
                **context: int) -> dict[int, tuple[Kind, ...]]:
    """`_label_run` for each (start, end) of `runs`, `workers` at once."""
    def label(run: tuple[int, int]) -> dict[int, tuple[Kind, ...]]:
        return _label_run(client, model, turns, *run, **context)

    if workers > 1 and len(runs) > 1:
        with ThreadPoolExecutor(min(workers, len(runs))) as pool:
            labelled = list(pool.map(label, runs))
    else:
        labelled = [label(run) for run in runs]
    return {i: kinds for found in labelled for i, kinds in found.items()}


def claude_judge(client: Any, *, model: str = MODEL, chunk: int = 50,
                 before: int = 10, after: int = 5, max_chars: int = 1500, workers: int = 1) -> Judge:
    """A Judge backed by the Claude API. `client` is an `anthropic.Anthropic()`; passing one
    is the Owner's choice to send these (already pseudonymised) messages to Anthropic.

    The thread is labelled `chunk` messages per request, each request also showing `before`
    earlier and `after` later messages marked as context only. Requests are independent, so
    `workers` of them run at once; a long chat otherwise takes one request time per 50
    messages. A request that does not end normally raises, so a failed call never passes as
    "nothing sensitive"."""

    def judge(turns: Sequence[Turn]) -> list[tuple[Kind, ...]]:
        runs = [(s, min(len(turns), s + chunk)) for s in range(0, len(turns), chunk)]
        found = _label_runs(client, model, turns, runs, workers=workers, before=before, after=after, max_chars=max_chars)
        return [found.get(i, ()) for i in range(len(turns))]

    return judge


def _consecutive(indices: Sequence[int], limit: int) -> list[tuple[int, int]]:
    """Ascending `indices` as (start, end) runs of neighbours, none longer than `limit`."""
    runs: list[tuple[int, int]] = []
    for i in indices:
        if runs and i == runs[-1][1] and i - runs[-1][0] < limit:
            runs[-1] = (runs[-1][0], i + 1)
        else:
            runs.append((i, i + 1))
    return runs


@dataclass
class PanelCounts:
    """What `panel_judge` has settled so far. `disputed`: messages the first two models gave different sets of
    kinds. `undecided`: those where the third model's set matched neither."""

    disputed: int = 0
    undecided: int = 0


def panel_judge(client: Any, *, chunk: int = 50, max_chars: int = 1500, workers: int = 1) -> tuple[Judge, PanelCounts]:
    """A Judge of three models (`PANEL_MODELS`), and its running counts.

    The first two each label every thread as `claude_judge` does, neither seeing the other's labels. A message
    whose two sets of kinds differ is disputed; the third model labels the disputed messages only (neighbours in
    one request, with `THIRD_BEFORE` earlier and `THIRD_AFTER` later messages as context) and is not told what
    the others said. If its set equals one of the two, that set wins. If all three differ the message gets every
    kind any of them named, so it goes to the Vault, and counts as `undecided`. Any failed request raises.

    Pass one `CappedClient` so the cap covers all three."""
    first, second, third = PANEL_MODELS
    readers = [claude_judge(client, model=m, chunk=chunk, max_chars=max_chars, workers=workers) for m in (first, second)]
    counts = PanelCounts()

    def judge(turns: Sequence[Turn]) -> list[tuple[Kind, ...]]:
        one, two = (read(turns) for read in readers)
        disputed = [i for i in range(len(turns)) if one[i] != two[i]]
        settled = _label_runs(client, third, turns, _consecutive(disputed, chunk), workers=workers,
                              before=THIRD_BEFORE, after=THIRD_AFTER, max_chars=max_chars)
        out, undecided = list(one), 0
        for i in disputed:
            found = settled.get(i, ())
            if found == two[i]:
                out[i] = two[i]
            elif found != one[i]:
                out[i] = tuple(k for k in KINDS if k in one[i] or k in two[i] or k in found)
                undecided += 1
        counts.disputed += len(disputed)
        counts.undecided += undecided
        return out

    return judge, counts


class _Estimator:
    """Stands in for the API client: prices each request under the assumptions above, sends nothing, and answers
    that no message is sensitive."""

    def __init__(self) -> None:
        self.usd: dict[str, float] = {}
        self.max_worst_usd = 0.0
        self.messages = self

    def create(self, **kw: Any) -> Any:
        model = kw["model"]
        start, last = map(int, re.match(r"Label messages (\d+) to (\d+)", kw["messages"][0]["content"]).groups())
        usage = Usage(input_tokens=CappedClient.request_chars(**kw) // CHARS_PER_TOKEN,
                      output_tokens=OUTPUT_TOKENS_PER_REQUEST + OUTPUT_TOKENS_PER_MESSAGE * (last - start + 1))
        self.usd[model] = self.usd.get(model, 0.0) + cost_usd(model, usage)
        self.max_worst_usd = max(self.max_worst_usd, CappedClient.worst_case_usd(**kw))
        answer = type("Block", (), {"type": "text", "text": '{"sensitive": []}'})
        return type("Response", (), {"stop_reason": "end_turn", "content": [answer]})


def estimate_usd(threads: Iterable[Sequence[Turn]], *, panel: bool) -> tuple[dict[str, float], float]:
    """(estimated USD per model, the largest single request's worst case) for judging `threads`, with no request
    sent. The reading models' requests are the ones `claude_judge` would build. The third model's are unknown
    before a run, so it is priced as `ASSUMED_DISPUTED_RATE` of the messages, each in its own request."""
    reading, settling = _Estimator(), _Estimator()
    models = PANEL_MODELS[:2] if panel else PANEL_MODELS[:1]
    readers = [claude_judge(reading, model=m) for m in models]
    for turns in threads:
        for read in readers:
            read(turns)
        if panel:
            _label_runs(settling, PANEL_MODELS[2], turns, [(i, i + 1) for i in range(len(turns))], workers=1,
                        before=THIRD_BEFORE, after=THIRD_AFTER, max_chars=1500)
    usd = {m: reading.usd.get(m, 0.0) for m in models}
    if panel:
        usd[PANEL_MODELS[2]] = settling.usd.get(PANEL_MODELS[2], 0.0) * ASSUMED_DISPUTED_RATE
    return usd, max(reading.max_worst_usd, settling.max_worst_usd)
