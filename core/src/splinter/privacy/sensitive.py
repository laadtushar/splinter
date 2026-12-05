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
from typing import Literal

Kind = Literal["health", "secret", "vice", "intimate"]

# Order is precedence when one Record matches several kinds.
_LEXICON: dict[Kind, list[str]] = {
    "health": [
        r"doctors?", r"dr\.?(?=\s)", r"hospital\w*", r"clinic", r"diagnos\w*", r"medicines?", r"meds",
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
        r"crush", r"hook ?up", r"sex\w*", r"break ?up", r"broke up",
    ],
}

_PATTERNS: dict[Kind, re.Pattern[str]] = {
    kind: re.compile(r"(?<![\w])(?:" + "|".join(words) + r")(?![\w])", re.IGNORECASE)
    for kind, words in _LEXICON.items()
}


def classify(text: str) -> tuple[Kind, ...]:
    """Every sensitive kind the text matches, in precedence order; empty if none."""
    return tuple(kind for kind, pattern in _PATTERNS.items() if pattern.search(text))
