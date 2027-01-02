"""Propose the names in one chat for a person to confirm, so Privacy can hide people who
are not in the contact list.

A name model run message by message mistakes short Hinglish lines ("thike", "kya hua")
for names. Looking across the whole chat helps: a real name is flagged in most places it
appears and with a high score; chat filler is not. Even so, the Owner's own spellings
survive any automatic filter, so the result is a ranked list a person ticks once
(`write_review`), and only ticked names are hidden (`read_review` returns them as
`Contact`s for the Detector). Measured on a real chat: docs/RESEARCH_LOG.md, 2026-12-05.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from ..private_files import write_private
from .detect import Contact
from .pseudonyms import normalise_name

Finder = Callable[[str], list[tuple[str, float]]]
"""Returns (span text, score) for each name the model finds in one text."""


@dataclass(frozen=True)
class NameCandidate:
    text: str  # lower-cased
    flagged: int  # times the model marked it as a name (`readable_names`: times written with a capital)
    occurrences: int  # times it appears as a whole word in the chat
    mean_score: float


def propose_names(texts: Iterable[str], find: Finder, *, min_rate: float = 0.3,
                  min_score: float = 0.7, common: frozenset[str] = frozenset()) -> list[NameCandidate]:
    """Candidates flagged in at least `min_rate` of their occurrences with a mean score of at
    least `min_score`, best first. A candidate whose every word is in `common` (ordinary
    words of the language) is left out. The defaults favour recall: a missed name leaks."""
    texts = list(texts)
    scores: dict[str, list[float]] = defaultdict(list)
    for text in texts:
        for span, score in find(text):
            key = " ".join(span.lower().split())
            if len(key) >= 2:
                scores[key].append(score)
    corpus = "\n".join(texts).lower()
    out = []
    for key, s in scores.items():
        if all(word in common for word in key.split()):
            continue
        occurrences = max(len(s), len(re.findall(r"(?<!\w)" + re.escape(key) + r"(?!\w)", corpus)))
        mean = sum(s) / len(s)
        if len(s) / occurrences >= min_rate and mean >= min_score:
            out.append(NameCandidate(key, len(s), occurrences, mean))
    return sorted(out, key=lambda c: (-c.mean_score, -c.flagged, c.text))


_WORD = re.compile(r"[^\W\d_]+")


def readable_names(texts: Iterable[str], people: Iterable[str]) -> list[NameCandidate]:
    """Names of `people` that can still be read in `texts`, which Privacy has already gone over: the check after an import.

    `people` are the names an export gives by itself (its correspondents, an address book). A name model reads the messages
    and misses some of them. Each candidate is a person's full name, or their first word where the rest does not follow.
    `flagged` counts the mentions written with a capital, because many first names are also ordinary words: a person ticks
    the real ones (`write_review`)."""
    by_first: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for name in people:
        words = tuple(_WORD.findall(name.lower()))
        if words and len(words[0]) >= 3:
            by_first[words[0]].add(words)
    seen, capital = Counter(), Counter()
    for text in texts:
        found = [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]
        lower = [w.lower() for w, _, _ in found]
        for i, word in enumerate(lower):
            if word not in by_first:
                continue
            fits = [n for n in by_first[word] if tuple(lower[i:i + len(n)]) == n
                    and all(found[j + 1][1] - found[j][2] <= 3 for j in range(i, i + len(n) - 1))]
            key = " ".join(max(fits, key=len, default=(word,)))
            seen[key] += 1
            capital[key] += found[i][0][0].isupper()
    out = [NameCandidate(k, capital[k], n, capital[k] / n) for k, n in seen.items()]
    return sorted(out, key=lambda c: (-c.mean_score, -c.flagged, c.text))


def write_review(candidates: list[NameCandidate], path: Path) -> None:
    """A tick list: change `[ ]` to `[x]` for each real person. To mark several spellings as
    one person, tick one line and write them together, comma-separated (`asha, ashu`)."""
    lines = ["# Tick [x] each real person's name. Comma-separate spellings of one person.",
             "# An unticked name stays readable: untick only what is no person, or somebody the public knows.", ""]
    lines += [f"- [ ] {c.text}  ({c.flagged}/{c.occurrences}, {c.mean_score:.2f})" for c in candidates]
    write_private(path, ("\n".join(lines) + "\n").encode("utf-8"), replace=True)


_TICKED = re.compile(r"^- \[[xX]\] (.+?)(?:\s{2,}\(.*\))?\s*$")


def read_review(path: Path) -> list[Contact]:
    """Each ticked line becomes one Contact; its first spelling is the handle."""
    people = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _TICKED.match(line)
        if m:
            names = [n.strip() for n in m.group(1).split(",") if n.strip()]
            people.append(Contact(names[0], tuple(names[1:])))
    return people


def with_ticked(known: Iterable[Contact], ticked: Iterable[Contact]) -> list[Contact]:
    """`known` people plus the ticked ones. A ticked line that names a known person (their handle, or a first word only one
    of them has) becomes that person's spellings, so nobody gets two Pseudonyms; the same line in two lists is one person."""
    known = list(known)
    by_handle = {normalise_name(c.handle): i for i, c in enumerate(known)}
    by_first: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(known):
        by_first[normalise_name(c.handle.split()[0])].append(i)
    extra: dict[str, Contact] = {}
    for t in ticked:
        key = normalise_name(t.handle)
        first = by_first.get(key, [])
        i = by_handle.get(key, first[0] if len(first) == 1 else None)
        old = known[i] if i is not None else extra.get(key, Contact(t.handle))
        merged = Contact(old.handle, tuple(dict.fromkeys(
            a for a in (*old.aliases, t.handle, *t.aliases) if normalise_name(a) != normalise_name(old.handle))))
        if i is not None:
            known[i] = merged
        else:
            extra[key] = merged
    return known + list(extra.values())


def gliner_finder(model_id: str = "urchade/gliner_multi_pii-v1", threshold: float = 0.3) -> Finder:
    """GLiNER (Apache-2.0) as a Finder. Needs the `names` extra; downloads the model once.
    urchade/gliner_multi_pii-v1 (Apache-2.0) found the most names on our Hinglish chat."""
    from gliner import GLiNER

    model = GLiNER.from_pretrained(model_id)

    def find(text: str) -> list[tuple[str, float]]:
        return [(e["text"], e["score"]) for e in model.predict_entities(text, ["person"], threshold=threshold)]

    return find
