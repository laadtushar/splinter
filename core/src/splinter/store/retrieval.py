"""The pure parts of retrieval (spec S1): fusion, recency weighting, empty-media filtering.

No database here, so each rule is unit-tested without one. The SQL that feeds these functions
is `PostgresRecordStore.retrieve`. Fusion is `retrieval_bench.rrf` (the benchmark's own, k=60);
the tokeniser feeding the FTS leg is the benchmark's `tokenize`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from ..eval.retrieval_bench import RRF_K, rrf, tokenize

# --- recency -----------------------------------------------------------------------------------
# weight(age) = FLOOR + (1 - FLOOR) * 0.5 ** (age_days / HALF_LIFE_DAYS)
# A Record as old as the half-life counts (1 + FLOOR) / 2 as much as one from the As-of date; one
# very old counts FLOOR. The floor keeps recency a tiebreaker: it can reorder near-equal matches
# but never demote a strong match to less than half its fused score. Age is measured back from
# the As-of date, not from today, so an As-of conversation sees the recency it would have had.
RECENCY_HALF_LIFE_DAYS = 180.0
RECENCY_FLOOR = 0.5


def recency_weight(age_days: float, *, half_life_days: float = RECENCY_HALF_LIFE_DAYS,
                   floor: float = RECENCY_FLOOR) -> float:
    if half_life_days <= 0 or not 0 <= floor <= 1:
        raise ValueError("half_life_days must be positive and floor within [0, 1]")
    age = max(0.0, age_days)  # a Record cannot be newer than As-of; clamp rather than exceed 1
    return floor + (1 - floor) * 0.5 ** (age / half_life_days)


def rank_candidates(rankings: Sequence[Sequence[int]], start_dates: Sequence[datetime], as_of: datetime, *,
                    depth: int = 100) -> list[tuple[int, float]]:
    """Fuse per-leg rankings of candidate indexes with RRF (k=60), multiply each fused score by the
    recency weight of the candidate's start date, and return (index, score) best first."""
    fused = rrf(rankings, k=RRF_K, depth=depth)
    scored = []
    for pos, idx in enumerate(fused, start=1):
        age_days = (as_of - start_dates[idx]).total_seconds() / 86400
        scored.append((idx, recency_weight(age_days) / (RRF_K + pos)))
    return sorted(scored, key=lambda t: (-t[1], t[0]))


# --- empty media -------------------------------------------------------------------------------
# About 16% of Records are media messages whose body is empty once export furniture is stripped
# (ingestion removes "<attached: ...>" and "<Media omitted>"). They carry nothing to retrieve.
_BLANK = r"[\s\u200b-\u200f\u202a-\u202e\ufeff]*"  # whitespace and invisible direction marks, not emoji
_MEDIA_ONLY = re.compile(rf"^{_BLANK}(<attached[^>]*>|<?(media|image|video|audio|sticker|gif|document) omitted>?)?{_BLANK}$", re.IGNORECASE)


def is_empty_media(text: str) -> bool:
    return not text.strip() or bool(_MEDIA_ONLY.match(text.strip()))


# --- query tokens ------------------------------------------------------------------------------
MAX_QUERY_TOKENS = 48


def query_tokens(text: str) -> list[str]:
    """Distinct lower-case word tokens, in order, for the OR query of the FTS leg."""
    seen: dict[str, None] = {}
    for t in tokenize(text):
        if len(t) > 1 or t.isdigit():
            seen.setdefault(t)
    return list(seen)[:MAX_QUERY_TOKENS]


@dataclass(frozen=True)
class Line:
    """One non-empty Record inside a returned exchange."""

    record_id: bytes
    event_date: datetime
    author: str  # 'owner' or a Pseudonym: the speaker, named
    text: str
    quotable: bool = False  # False unless the store says so: only a quotable Record's words may be repeated to a reader


@dataclass(frozen=True)
class RetrievedUnit:
    """An exchange (~256 tokens) returned to the generator."""

    unit_id: bytes
    start_date: datetime
    thread: str
    score: float
    lines: tuple[Line, ...]


@dataclass(frozen=True)
class StyleCandidate:
    """One of the Owner's own messages offered to a style pool, with the source it came from (the
    pool classifies the channel type from `source_kind`)."""

    line: Line
    source_kind: str
    thread: str
