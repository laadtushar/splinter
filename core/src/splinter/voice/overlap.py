"""The training text against the frozen test set (pre-registration Amendment 2i, item 5). Pure: no I/O.

Texts are compared after Unicode NFKC, case folding, removal of Pseudonyms and collapsing of whitespace. A word is a
whitespace-separated token of that text (`\\w+` would cut a Devanagari word at its vowel signs). A training target equal to a test
item's text is removed when it has `MIN_WORDS` words, and kept and counted when shorter. A kept target and a test item, both of
`MIN_WORDS` words or more and not equal, are near when the Jaccard similarity of their character `NGRAM`-gram sets is at least
`JACCARD`: the test item is flagged. The similarity is exact. To stay fast, only pairs that share one of each side's rarest grams are
scored (prefix filtering: two sets that similar must share one).
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..eval.questions import fold
from ..privacy.pseudonyms import PSEUDONYM

MIN_WORDS = 5
NGRAM = 5
JACCARD = 0.5
BANDS = ((1, "1-4"), (MIN_WORDS, "5-9"), (10, "10-19"), (20, "20+"))


def normalise(text: str) -> str:
    # Pseudonyms go before the case folding, which they would not survive as `PSEUDONYM` knows them
    return fold(PSEUDONYM.sub(" ", unicodedata.normalize("NFKC", text)))


def grams(normalised: str) -> set[str]:
    return {normalised[i:i + NGRAM] for i in range(len(normalised) - NGRAM + 1)}


@dataclass(frozen=True)
class TestItem:
    item_id: str
    text: str  # the Owner's real reply
    relationship: str
    kind: str


@dataclass(frozen=True)
class Comparison:
    removed: frozenset[str]  # target ids
    short_exact: frozenset[str]  # target ids
    near: frozenset[tuple[str, str]]  # (target id, item id)

    @property
    def flagged(self) -> list[str]:
        return sorted({item for _, item in self.near})


def compare(targets: Mapping[str, str], items: Sequence[TestItem]) -> Comparison:
    """`targets`: id -> training target text."""
    mine = {t: normalise(text) for t, text in targets.items()}
    theirs = [(it.item_id, normalise(it.text)) for it in items]
    same = {n for _, n in theirs if n}
    removed = frozenset(t for t, n in mine.items() if n in same and len(n.split()) >= MIN_WORDS)
    short = frozenset(t for t, n in mine.items() if n in same and len(n.split()) < MIN_WORDS)

    long_items = [(i, n, grams(n)) for i, n in theirs if len(n.split()) >= MIN_WORDS]
    by_text: dict[str, list[str]] = defaultdict(list)
    for t, n in mine.items():
        if t not in removed and len(n.split()) >= MIN_WORDS:
            by_text[n].append(t)
    seen_in = Counter(g for _, _, gs in long_items for g in gs)

    def rarest(gs: set[str]) -> list[str]:
        return sorted(gs, key=lambda g: (seen_in[g], g))[:len(gs) - math.ceil(JACCARD * len(gs)) + 1]

    index: dict[str, list[int]] = defaultdict(list)
    for k, (_, _, gs) in enumerate(long_items):
        for g in rarest(gs):
            index[g].append(k)
    near = set()
    for n, ids in by_text.items():
        gs = grams(n)
        for k in {k for g in rarest(gs) for k in index.get(g, ())}:
            item, other, hs = long_items[k]
            if other != n:
                both = len(gs & hs)
                if both >= JACCARD * (len(gs) + len(hs) - both):
                    near.update((t, item) for t in ids)
    return Comparison(removed, short, frozenset(near))


def _band(text: str) -> str:
    words = len(normalise(text).split())
    return next((name for low, name in reversed(BANDS) if words >= low), BANDS[0][1])


def _tally(texts: Sequence[str]) -> dict:
    by = Counter(map(_band, texts))
    return {"n": len(texts), "by_words": {name: by[name] for _, name in BANDS}}


def counts(targets: Mapping[str, str], items: Sequence[TestItem], c: Comparison) -> dict:
    """Counts only, by word-length band (of the target; of the item for items; a near pair by its target)."""
    flagged = set(c.flagged)
    hit = [it for it in items if it.item_id in flagged]
    return {"targets_compared": _tally(list(targets.values())), "items_compared": _tally([it.text for it in items]),
            "removed": _tally([targets[t] for t in c.removed]), "short_exact_kept": _tally([targets[t] for t in c.short_exact]),
            "near_pairs": _tally([targets[t] for t, _ in c.near]),
            "flagged_items": _tally([it.text for it in hit]) | {"by_relationship_class": dict(sorted(Counter(it.relationship for it in hit).items())),
                                                               "by_kind": dict(sorted(Counter(it.kind for it in hit).items()))}}
