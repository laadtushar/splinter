"""The training text against the frozen test set (pre-registration Amendment 2i item 5, Amendment 2k). Pure: no I/O.

Texts are compared after Unicode NFKC, case folding, removal of Pseudonyms and collapsing of whitespace. A word is a
whitespace-separated token of that text (`\\w+` would cut a Devanagari word at its vowel signs). A training target equal to a test
item's text is removed when it has `MIN_WORDS` words, and kept and counted when shorter. A kept target and a test item, both of
`MIN_WORDS` words or more and not equal, are near when the Jaccard similarity of their character `NGRAM`-gram sets is at least
`JACCARD`, or when at least `INSIDE` of the item's grams are in the target (the reply sent again inside a longer message, which
Jaccard scores low for its length alone): the test item is flagged. The similarity is exact. To stay fast, only pairs that share one
of the item's rarest grams are scored (prefix filtering: sets that similar must share one).

`earlier_copies` asks the same of the Records a reply may retrieve: a test item whose text an earlier Record of the Owner's already
holds, word for word or nearly, is flagged too, because the arms with retrieval can hand it back and A0 cannot.

`repeated` compares the training targets with one another (Amendment 2n): of a text of `MIN_WORDS` words or more sent several times,
such as one letter to thirteen people, only the first is a target. "A sequence that is present 10 times in the training data is on
average generated ~1000x more often than a sequence that is present only once" (arXiv 2202.06539).
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from ..eval.questions import fold
from ..privacy.pseudonyms import PSEUDONYM

MIN_WORDS = 5
NGRAM = 5
JACCARD = 0.5
INSIDE = 0.8
REPEAT = 0.8  # the Jaccard threshold of "Deduplicating Training Data Makes Language Models Better" (arXiv 2107.06499)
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
    date: datetime | None = None  # the reply's own; `earlier_copies` needs it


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

    return Comparison(removed, short, frozenset(_near({t: n for t, n in mine.items() if t not in removed}, theirs)))


def _rarest(gs: set[str], share: float, seen_in: Mapping[str, int]) -> list[str]:
    """The grams of `gs` of which a set must hold one if it is to share `share` of them: all but the most common ones."""
    return sorted(gs, key=lambda g: (seen_in[g], g))[:len(gs) - math.ceil(share * len(gs)) + 1]


def repeated(targets: Sequence[tuple[str, str]]) -> frozenset[str]:
    """`targets`: (id, text) in time order. Ids of those of `MIN_WORDS` words or more that say what an earlier one said: the same
    text, or at least `REPEAT` of all their grams shared with one that stays. Shorter ones repeat by nature and are left alone."""
    mine = [(t, n, grams(n)) for t, n in ((t, normalise(text)) for t, text in targets) if len(n.split()) >= MIN_WORDS]
    seen_in = Counter(g for _, _, gs in mine for g in gs)
    texts: set[str] = set()
    stay: list[set[str]] = []
    holding: dict[str, list[int]] = defaultdict(list)  # gram -> the places in `stay` of the texts that have it among their rarest
    again = set()
    for t, n, gs in mine:
        rare = _rarest(gs, REPEAT, seen_in)
        if n in texts or any(len(gs & stay[k]) >= REPEAT * len(gs | stay[k]) for k in {k for g in rare for k in holding.get(g, ())}):
            again.add(t)
            continue
        texts.add(n)
        for g in rare:
            holding[g].append(len(stay))
        stay.append(gs)
    return frozenset(again)


def _near(mine: Mapping[str, str], theirs: Sequence[tuple[str, str]]) -> set[tuple[str, str]]:
    """The (id, item id) pairs of `MIN_WORDS` words or more that are near and not equal, over normalised texts."""
    long_items = [(i, n, grams(n)) for i, n in theirs if len(n.split()) >= MIN_WORDS]
    by_text: dict[str, list[str]] = defaultdict(list)
    for t, n in mine.items():
        if len(n.split()) >= MIN_WORDS:
            by_text[n].append(t)
    seen_in = Counter(g for _, _, gs in long_items for g in gs)
    similar: dict[str, list[int]] = defaultdict(list)
    inside: dict[str, list[int]] = defaultdict(list)
    for k, (_, _, gs) in enumerate(long_items):
        for g in _rarest(gs, JACCARD, seen_in):
            similar[g].append(k)
        for g in _rarest(gs, INSIDE, seen_in):
            inside[g].append(k)
    near = set()
    for n, ids in by_text.items():
        gs = grams(n)
        for k in {k for g in _rarest(gs, JACCARD, seen_in) for k in similar.get(g, ())} | {k for g in gs for k in inside.get(g, ())}:
            item, other, hs = long_items[k]
            if other != n:
                both = len(gs & hs)
                if both >= JACCARD * (len(gs) + len(hs) - both) or both >= INSIDE * len(hs):
                    near.update((t, item) for t in ids)
    return near


def earlier_copies(records: Mapping[str, tuple[datetime, str]], items: Sequence[TestItem]) -> list[str]:
    """Ids of the items whose text stands in a Record dated before them: equal, near, or inside it. `records`: the Owner's own,
    id -> (date, text)."""
    mine = {r: normalise(text) for r, (_, text) in records.items()}
    theirs = [(it.item_id, normalise(it.text)) for it in items]
    by_text: dict[str, list[str]] = defaultdict(list)
    for r, n in mine.items():
        if len(n.split()) >= MIN_WORDS:
            by_text[n].append(r)
    pairs = _near(mine, theirs) | {(r, i) for i, n in theirs for r in by_text.get(n, ())}
    date = {it.item_id: it.date for it in items}
    return sorted({i for r, i in pairs if records[r][0] < date[i]})


def _band(text: str) -> str:
    words = len(normalise(text).split())
    return next((name for low, name in reversed(BANDS) if words >= low), BANDS[0][1])


def _tally(texts: Sequence[str]) -> dict:
    by = Counter(map(_band, texts))
    return {"n": len(texts), "by_words": {name: by[name] for _, name in BANDS}}


def counts(targets: Mapping[str, str], items: Sequence[TestItem], c: Comparison, copies: Sequence[str] = ()) -> dict:
    """Counts only, by word-length band (of the target; of the item for items; a near pair by its target). `copies`: the ids
    `earlier_copies` gave, flagged with the comparison's own."""
    flagged = {*c.flagged, *copies}
    hit = [it for it in items if it.item_id in flagged]
    return {"targets_compared": _tally(list(targets.values())), "items_compared": _tally([it.text for it in items]),
            "removed": _tally([targets[t] for t in c.removed]), "short_exact_kept": _tally([targets[t] for t in c.short_exact]),
            "near_pairs": _tally([targets[t] for t, _ in c.near]),
            "items_with_an_earlier_copy": _tally([it.text for it in items if it.item_id in set(copies)]),
            "flagged_items": _tally([it.text for it in hit]) | {"by_relationship_class": dict(sorted(Counter(it.relationship for it in hit).items())),
                                                               "by_kind": dict(sorted(Counter(it.kind for it in hit).items()))}}
