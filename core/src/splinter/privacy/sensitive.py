"""Which Records hold special-category or Owner-private content (FR-2.3, FR-2.4).

A word list, not a model: no open classifier covers health and confided secrets in
romanised Hindi-English chat (cardiffnlp's sensitive-content models, arXiv 2411.19832,
cover drugs, sex and self-harm in English tweets only). The lists favour recall: a miss
can later reach a Grantee, while a false hit only moves a Record into the Vault, which
the Owner still sees. Precision and recall are measured on the Owner's own review of a
real chat, not on the synthetic corpus these lists were written beside.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from .pseudonyms import PSEUDONYM

Kind = Literal["health", "secret", "vice", "intimate"]

# Order is precedence when one Record matches several kinds.
_LEXICON: dict[Kind, list[str]] = {
    "health": [
        r"doctors?", r"dr\.?(?=\s)", r"gp", r"a ?& ?e", r"nhs", r"anti ?depressants?", r"hospital\w*", r"clinic", r"diagnos\w*", r"medicines?", r"meds",
        r"tablets?", r"pills?", r"prescri\w*", r"therap(y|ist|ies)", r"counsell?(or|ing)", r"psychiatr\w*",
        r"psycholog\w*", r"anxiety", r"anxious", r"depress\w*", r"antidepressants?", r"panic attacks?",
        r"bp", r"blood pressure", r"sugar level", r"diabet\w*", r"surgery", r"fever", r"bukhaa?r",
        r"bee?maa?r\w*", r"tabiy[ae]t", r"dawai", r"dawa", r"ilaa?j", r"injur(y|ed)", r"fracture",
        r"covid", r"blood test", r"mri", r"x-?ray", r"scan report", r"pregnan\w*", r"hiv", r"std",
        r"mental health", r"insomnia", r"adhd", r"ocd", r"migraine", r"allerg\w*", r"asthma",
        r"cancer", r"tumou?r", r"chemo", r"sick", r"unwell", r"not well", r"self[- ]harm", r"suicid\w*",
    ],
    "secret": [
        r"don'?t tell", r"do not tell", r"kisi ?ko (bhi )?(mat|na|nahi) bata\w*", r"mat batana",
        r"between (us|you and me)", r"secret\w*", r"confidential", r"haven'?t told", r"never told",
        r"nobody knows", r"no ?one knows", r"kisi ?ko pata nahi", r"off the record", r"raaz",
    ],
    "vice": [
        r"drunk", r"drinks?", r"drinking", r"beers?", r"whiske?y", r"vodka", r"rum", r"daa?ru",
        r"sharaa?b", r"pegs?", r"hang ?over", r"hungover", r"smok\w*", r"cigarettes?", r"cigs?", r"sutta",
        r"weed", r"ganja", r"stoned", r"edibles?", r"shrooms", r"cocaine", r"mdma", r"molly", r"lsd",
        r"gambl\w*", r"betting", r"casino", r"porn\w*",
    ],
    "intimate": [
        r"dating", r"tinder", r"bumble", r"hinge app", r"girl ?friend", r"boy ?friend", r"gf", r"bf",
        r"crush", r"hook ?up", r"(right |left )?swip(e|ed|ing)", r"sex\w*", r"break ?up", r"broke up",
    ],
}

KINDS_ORDER: tuple[Kind, ...] = tuple(_LEXICON)
"""Precedence order of the kinds, as `classify` returns them."""

_PATTERNS: dict[Kind, re.Pattern[str]] = {
    kind: re.compile(r"(?<![\w])(?:" + "|".join(words) + r")(?![\w])", re.IGNORECASE)
    for kind, words in _LEXICON.items()
}


_STRETCH = re.compile(r"(\w)\1{2,}")

# --- another language's words (a language pack: `twin.prompts.LanguagePack`, docs/REPLICATE.md) ---------------------------------
WORD_KINDS = (*KINDS_ORDER, "religion_or_caste", "money_trouble", "other_person", "password")
"""Every list a pack states: the kinds above, the three of the leak check on a draft (`twin.leak`), and the words for "password"."""
_SHIPPED_LANGUAGES = re.compile(r"(?:en|hi-latn)(?:-|$)", re.IGNORECASE)  # what the lists in this repository are written in


def _plain(text: str) -> str:
    """`text` with case, accents and the curly apostrophe left out, so that "DEPRESIÓN", "depresión" and "depresion" are one word. The vowel
    signs of other scripts stay (combining class below 200): there they are letters, not accents."""
    text = unicodedata.normalize("NFKD", text.replace("\u2019", "'")).casefold()
    return unicodedata.normalize("NFC", "".join(c for c in text if unicodedata.combining(c) < 200))


def _entry(entry: object) -> str:
    """One plain word or phrase of a pack as a pattern over `_plain` text: whole words, any spacing between them. A `*` at an end lets the word go
    on there ("deprim*"); a script written without spaces needs one at both ends ("*癌*"). ValueError on an entry that could not match as meant."""
    word = _plain(entry).strip() if isinstance(entry, str) else ""
    parts = word.strip("*").split()
    if not parts or "*" in "".join(parts):
        raise ValueError(f"{entry!r} is not a word or phrase (a * may stand only at its start or end)")
    if _STRETCH.search(word):
        raise ValueError(f"{entry!r} has one letter three times running, which is shortened in a message before it is read")
    return ("" if word.startswith("*") else r"(?<!\w)") + r"\s+".join(map(re.escape, parts)) + ("" if word.endswith("*") else r"(?!\w)")


@dataclass(frozen=True)
class WordLists:
    """Whose words the checks read: `SHIPPED` is the lists of this repository alone, as every check used them before there were packs."""

    own: Mapping[str, re.Pattern[str]] = field(default_factory=dict)  # kind -> a pack's words
    replaced: frozenset[str] = frozenset()  # kinds whose shipped list is not read

    @classmethod
    def of_pack(cls, language: str, add: Mapping[str, object], replace: Mapping[str, object]) -> WordLists:
        """The lists a pack states: `replace` holds the kinds whose words stand alone, `add` those whose words join the shipped ones. ValueError when a
        kind is missing, unless the shipped lists are in that language: in any other one they find next to nothing and say nothing about it."""
        problems, own = [], {}
        missing = [k for k in WORD_KINDS if k not in add and k not in replace]
        if missing and not _SHIPPED_LANGUAGES.match(language):
            problems.append(f"no word list for {', '.join(missing)}: the shipped lists are English and romanised Hindi and would not protect somebody who "
                            f"writes {language!r}, so state each under [replace] or [add]")
        for kind, entries in [*add.items(), *replace.items()]:
            if kind not in WORD_KINDS:
                problems.append(f"unknown word list {kind!r} (known: {', '.join(WORD_KINDS)})")
            elif kind in own or (kind in add and kind in replace):
                problems.append(f"{kind} is under both [add] and [replace]")
            elif not isinstance(entries, list) or not entries:
                problems.append(f"{kind} must be a list with at least one word")
            else:
                try:
                    own[kind] = re.compile("|".join(map(_entry, entries)))
                except ValueError as e:
                    problems.append(f"{kind}: {e}")
        if problems:
            raise ValueError("; ".join(dict.fromkeys(problems)))
        return cls(own, frozenset(replace))

    def hit(self, kind: str, shipped: re.Pattern[str], text: str) -> bool:
        """Whether `text` holds a word of `kind`; `shipped` is this repository's pattern for it."""
        if kind not in self.replaced and shipped.search(text):
            return True
        return kind in self.own and bool(self.own[kind].search(_STRETCH.sub(r"\1", _plain(text))))

    def beside_password(self, text: str) -> list[str]:
        """The token before each of the pack's words for "password" and the four after it ("contraseña del wifi es ...")."""
        if "password" not in self.own:
            return []
        plain = _plain(text)
        near = [t for m in self.own["password"].finditer(plain) for t in (*plain[:m.start()].split()[-1:], *plain[m.end():].split()[:4])]
        return [t for t in near if len(t) >= 6]


SHIPPED = WordLists()


def classify(text: str, words: WordLists = SHIPPED) -> tuple[Kind, ...]:
    """Every sensitive kind the text matches, in precedence order; empty if none.
    Stretched spellings ("drunkkkk") are squeezed first; doubled letters are kept."""
    text = _STRETCH.sub(r"\1", text)
    return tuple(kind for kind, pattern in _PATTERNS.items() if words.hit(kind, pattern, text))


_URL_OR_EMAIL = re.compile(r"^(\w+://|www\.)|^[\w.+-]+@[\w-]+\.[\w.]+$")
_WRAP = "()[]{}<>【】\"',.;:"
# Paths, file names and lists ("GPT-4/Claude", "Final_Draft_v2") are words joined, not one token.
_JOINERS = re.compile(r"[/_()]+")
# "Name@123", "Pune#2024": hand-picked passwords. Not after @ or . (emails, handles, versions).
_NAME_SYMBOL_DIGITS = re.compile(r"(?<![\w@.])[A-Za-z]{3,}[@#$!&*][0-9]{2,}")
_NEAR_PASSWORD = (  # the token after the word, and the token before it
    re.compile(r"\b(?:password|passcode|pwd)\b\W{0,3}(?:(?:is|hai)\s+)?(\S{6,})", re.IGNORECASE),
    re.compile(r"(\S{6,})\s+(?:password|passcode|pwd)\b", re.IGNORECASE),
)


def _class(c: str) -> str:
    return "u" if c.isupper() else "l" if c.islower() else "d" if c.isdigit() else "s"


def looks_like_credential(text: str, words: WordLists = SHIPPED) -> bool:
    """A password-shaped token: 10+ characters once wrapping punctuation is stripped, no
    spaces, not a URL or email, both cases and a digit, and switching character
    class on at least 45% of steps (real words and promo codes switch far less). Also the
    shapes people pick by hand, which switch class too rarely for that test: a word, a symbol
    and digits ("Name@123"); a letters-and-digits token right before or after "password"; a
    message that is one mixed-case token with digits. Chats carry shared logins; such a Record
    is dropped whoever wrote it, and reaches neither the Record store nor the Vault. Measured
    in docs/RESEARCH_LOG.md (2026-12-05 and 2026-12-06).

    Pseudonyms are read as a plain word: they mix letters and digits by design, and the
    privacy step's own output must pass this check (257 of 31,657 real output lines failed it
    on Pseudonyms alone)."""
    text = PSEUDONYM.sub("Person", text)
    if _NAME_SYMBOL_DIGITS.search(text):
        return True
    near = [] if "password" in words.replaced else [m.group(1) for rx in _NEAR_PASSWORD for m in rx.finditer(text)]
    for token in (t.strip(_WRAP) for t in near + words.beside_password(text)):
        if not _URL_OR_EMAIL.search(token) and any(c.isalpha() for c in token) and any(c.isdigit() for c in token):
            return True
    lone = text.strip().strip(_WRAP)
    if len(lone) >= 8 and len(lone.split()) == 1 and not _URL_OR_EMAIL.search(lone):
        kinds = [_class(c) for c in lone]
        if {"u", "l", "d"} <= set(kinds) and sum(a != b for a, b in zip(kinds, kinds[1:])) >= 4:
            return True
    tokens = [w.strip(_WRAP) for w in text.split()]
    for token in (part for w in tokens if not _URL_OR_EMAIL.search(w) for part in _JOINERS.split(w)):
        token = token.strip(_WRAP)
        if len(token) < 10:
            continue
        kinds = [_class(c) for c in token]
        if not ({"u", "l"} <= set(kinds) and "d" in kinds):
            continue
        switches = sum(a != b for a, b in zip(kinds, kinds[1:]))
        if switches / (len(token) - 1) >= 0.45:
            return True
    return False
