"""The Owner's elicited answers: a folder holding `elicitation.jsonl` (pre-registration Amendment 1g, item 6).

Every line is one answer the Owner gave to a fixed question: a questionnaire item, a two-way choice or an interview
question. It becomes one Record, the Owner's own words, dated when it was answered. The line carries the question's
wording beside the answer because an answer alone ("Moderately Accurate", "b") means nothing to a reader; the
wording is the instrument's, not a Counterpart's, so no third party appears.

Fields, all required unless marked:

  id          the item's id in its instrument file (`ipip120-001`, `att-07`, `interview-s1-03`); unique per file
  instrument  the instrument (`ipip-neo-120`, `pvq-rr`, `mfq-2`, `everyday-attitudes-v1`, `interview`); the thread
  kind        `rating`, `choice` or `interview`
  prompt      the item text, the choice's prompt, or the interviewer's question
  answer      the scale label, the chosen option's text, or what the Owner typed
  at          when it was answered: ISO-8601 with a UTC offset (a naive time is refused, never guessed)
  frame       rating only: `describes` ("how well … describes me") or `like` ("how much … is like me")
  n, points   rating only: the chosen point and the scale's length (1 <= n <= points)
  options     choice only: the two options' texts, one of which is `answer`

Bodies, fixed here so every arm reads the same text (no trait score is ever computed):

  rating     Asked how well "<prompt>" describes me, I answered: <answer> (<n> of <points>).
             Asked how much "<prompt>" is like me, I answered: <answer> (<n> of <points>).
  choice     Asked "<prompt>", between "<a>" and "<b>", I chose: "<answer>".
  interview  Asked "<prompt>", I answered:
             <answer>

A malformed line is one ParseError; the rest continue. Retest answers (the second answer to a sampled item) are not
written to this file: they are kept for the agreement rate only and never become Records.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime, tzinfo
from pathlib import Path

from ..model import RawRecord, normalise_body
from . import ParseError

FILE_NAME = "elicitation.jsonl"
KINDS = ("rating", "choice", "interview")
FRAMES = {"describes": 'Asked how well "{p}" describes me, I answered: {a} ({n} of {k}).',
          "like": 'Asked how much "{p}" is like me, I answered: {a} ({n} of {k}).'}
_MAX_BYTES = 10 * 1024 * 1024
_MAX_FIELD = 8000


def _text(line: dict, key: str) -> str:
    value = line.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > _MAX_FIELD:
        raise ValueError(f"'{key}' must be a non-empty string of at most {_MAX_FIELD} characters")
    return normalise_body(value)


def _when(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("'at' must be an ISO-8601 time")
    when = datetime.fromisoformat(value.strip())
    if when.tzinfo is None or when.utcoffset() is None:
        raise ValueError(f"'at' has no UTC offset: {value!r}")
    return when


def body_of(line: dict) -> str:
    """The Record's text for one answer line (ValueError when the line is malformed)."""
    kind = line.get("kind")
    if kind not in KINDS:
        raise ValueError(f"'kind' must be one of {', '.join(KINDS)}")
    prompt, answer = _text(line, "prompt"), _text(line, "answer")
    if kind == "rating":
        n, k, frame = line.get("n"), line.get("points"), line.get("frame")
        if frame not in FRAMES:
            raise ValueError("a rating needs 'frame': 'describes' or 'like'")
        if not (type(n) is int and type(k) is int and 2 <= k <= 11 and 1 <= n <= k):
            raise ValueError("a rating needs integers 'n' and 'points' with 1 <= n <= points")
        return FRAMES[frame].format(p=prompt, a=answer, n=n, k=k)
    if kind == "choice":
        options = line.get("options")
        if not (isinstance(options, list) and len(options) == 2 and all(isinstance(o, str) and o.strip() for o in options)):
            raise ValueError("a choice needs 'options': two non-empty strings")
        a, b = (normalise_body(o) for o in options)
        if answer not in (a, b):
            raise ValueError("a choice's 'answer' must be one of its 'options'")
        return f'Asked "{prompt}", between "{a}" and "{b}", I chose: "{answer}".'
    return f'Asked "{prompt}", I answered:\n{answer}'


class ElicitationParser:
    source_kind = "elicitation"

    def detect(self, path: Path) -> bool:
        return path.is_dir() and (path / FILE_NAME).is_file()

    def parse(self, path: Path, owner_handles: frozenset[str], tz: tzinfo) -> Iterator[RawRecord | ParseError]:
        # `tz` is unused: every answer carries its own offset, and a naive one is refused rather than guessed.
        file = path / FILE_NAME
        try:
            if file.stat().st_size > _MAX_BYTES:
                raise ValueError(f"over {_MAX_BYTES} bytes")
            lines = file.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, ValueError) as exc:
            yield ParseError(f"{FILE_NAME}: {type(exc).__name__}: {exc}")
            return
        handle = sorted(owner_handles)[0] if owner_handles else "owner"
        seen: set[tuple[str, str]] = set()
        for number, raw in enumerate(lines, start=1):
            if not raw.strip():
                continue
            try:
                line = json.loads(raw)
                if not isinstance(line, dict):
                    raise ValueError("not a JSON object")
                item, instrument = _text(line, "id"), _text(line, "instrument")
                if (instrument, item) in seen:
                    raise ValueError(f"{instrument}/{item} is answered twice; keep one answer per item")
                record = RawRecord(source_kind=self.source_kind, source_ref=f"{file}#{item}", event_date=_when(line.get("at")),
                                   author_role="owner", author_handle=handle, thread_ref=instrument, body=body_of(line))
            except (ValueError, TypeError) as exc:  # JSONDecodeError is a ValueError
                yield ParseError(f"{FILE_NAME} line {number}: {exc}")
                continue
            seen.add((instrument, item))
            yield record
