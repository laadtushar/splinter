"""What an Owner's rewrite changed, computed on the server (spec #65 S7, §4.4): never taken from the client.

`edit_distance` is the Levenshtein distance in characters between the reply the Grantee saw and the rewrite, both
NFC-normalised with surrounding whitespace removed (so a trailing newline is not an edit). `edit_class` buckets it
by the share of the longer text that changed. The buckets are an analysis aid, not a threshold anyone registered
[Guessing: 5/25/60 percent are round numbers, not tuned]:

  typo     at most 5% of the longer text (a corrected word or punctuation)
  light    over 5% and at most 25%
  heavy    over 25% and at most 60%
  replace  over 60%: in effect a different reply

This module needs nothing but the standard library, so it runs in the `core` CI job that installs only `.[dev]`.
"""

from __future__ import annotations

import unicodedata

CLASSES = ("typo", "light", "heavy", "replace")
_BOUNDS = ((0.05, "typo"), (0.25, "light"), (0.60, "heavy"))


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between `a` and `b` after normalisation (insert, delete, substitute: cost 1 each)."""
    a, b = _norm(a), _norm(b)
    while a and b and a[0] == b[0]:  # the common ends cost nothing and shrink the table
        a, b = a[1:], b[1:]
    while a and b and a[-1] == b[-1]:
        a, b = a[:-1], b[:-1]
    if not a or not b:
        return len(a) + len(b)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_class(distance: int, a: str, b: str) -> str:
    """The bucket for `distance` between `a` and `b`; ValueError for 0 (nothing was changed: not a rewrite)."""
    if distance <= 0:
        raise ValueError("an unchanged text is not an edit")
    share = distance / max(len(_norm(a)), len(_norm(b)), 1)
    for bound, name in _BOUNDS:
        if share <= bound:
            return name
    return "replace"


def edit_stats(shown: str, rewrite: str) -> tuple[int, str]:
    """(distance, class) of a rewrite of `shown`; ValueError when they are the same text."""
    d = edit_distance(shown, rewrite)
    return d, edit_class(d, shown, rewrite)
