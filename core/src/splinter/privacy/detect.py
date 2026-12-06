"""Layered identifier detection on Presidio (MIT): contact dictionary, phone and email
recognisers, postal addresses by postcode or PIN (`address.py`), and optionally spaCy NER
for names outside the dictionary.

spaCy's English NER mislabels common Hinglish words ("kal", "haan pakka") as PERSON,
so NER is off by default and switched on only where measurement shows it pays."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property

from presidio_analyzer import AnalyzerEngine, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import EmailRecognizer, PhoneRecognizer

from .address import find_addresses
from .pseudonyms import normalise_name

CONTACT = "CONTACT"
# A capitalised word right after a known first name is taken as its surname. Honorifics
# are not. The span gets its own identity unless the full name is a known alias, so
# "Rohan Kapoor" is not merged with the contact "Rohan".
_SURNAME = re.compile(r" ([A-Z][a-z]{2,})\b")
_NOT_SURNAMES = frozenset({"Bhai", "Bhaiya", "Sir", "Ji", "Bro", "Didi", "Uncle", "Aunty", "Ka", "Ko", "Ke", "Ki", "Se", "Ne"})
_DATE = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$|^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}$")


def _plausible_phone(value: str) -> bool:
    """POSSIBLE leniency also matches PIN codes and dates; keep 10+ digit non-dates."""
    return sum(ch.isdigit() for ch in value) >= 10 and not _DATE.match(value.strip())


@dataclass(frozen=True)
class Contact:
    """A known Counterpart: their handle as it appears in exports and other names for them."""

    handle: str
    aliases: tuple[str, ...] = ()

    @property
    def identity(self) -> str:
        return "contact:" + normalise_name(self.handle)

    def names(self) -> tuple[str, ...]:
        first = self.handle.split()[0] if self.handle.split() else self.handle
        return tuple(dict.fromkeys([self.handle, first, *self.aliases]))


@dataclass(frozen=True)
class Span:
    kind: str  # name | phone | email | address
    start: int
    end: int
    identity: str | None  # contact identity, "name:<n>" for other people, None otherwise


class Detector:
    def __init__(self, contacts: list[Contact], *, use_ner: bool = False, ner_threshold: float = 0.85,
                 phone_regions: tuple[str, ...] = ("IN", "GB")):
        self.contacts = contacts
        self.use_ner = use_ner
        self.ner_threshold = ner_threshold
        self._phone_regions = phone_regions
        self._by_name = {normalise_name(n): c.identity for c in contacts for n in c.names()}

    @cached_property
    def _engine(self) -> AnalyzerEngine:
        registry = RecognizerRegistry(supported_languages=["en"])
        registry.add_recognizer(EmailRecognizer())
        # leniency 0 = POSSIBLE: an invalid-but-plausible number is still identifying
        registry.add_recognizer(PhoneRecognizer(supported_regions=self._phone_regions, leniency=0))
        names = sorted({n for c in self.contacts for n in c.names()}, key=len, reverse=True)
        if names:
            registry.add_recognizer(PatternRecognizer(supported_entity=CONTACT, deny_list=names))
        nlp = None
        if self.use_ner:
            from presidio_analyzer.predefined_recognizers import SpacyRecognizer

            registry.add_recognizer(SpacyRecognizer(supported_entities=["PERSON"]))
            nlp = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
            }).create_engine()
        return AnalyzerEngine(registry=registry, nlp_engine=nlp, supported_languages=["en"])

    def find(self, text: str) -> list[Span]:
        kinds = {"EMAIL_ADDRESS": "email", "PHONE_NUMBER": "phone", CONTACT: "name", "PERSON": "name"}
        wanted = [k for k in kinds if k != "PERSON" or self.use_ner]
        results = self._engine.analyze(text, language="en", entities=wanted)
        # a postal address is replaced whole, names and numbers inside it included
        spans: list[Span] = [Span("address", a, b, None) for a, b in find_addresses(text)]
        # strongest first: dictionary and pattern hits beat NER; then longer beats shorter
        rank = {CONTACT: 0, "EMAIL_ADDRESS": 0, "PHONE_NUMBER": 1, "PERSON": 2}
        for r in sorted(results, key=lambda r: (rank[r.entity_type], -(r.end - r.start))):
            if r.entity_type == "PERSON" and r.score < self.ner_threshold:
                continue
            if r.entity_type == "PHONE_NUMBER" and not _plausible_phone(text[r.start:r.end]):
                continue
            if any(r.start < s.end and s.start < r.end for s in spans):
                continue
            end = r.end
            if r.entity_type == CONTACT:  # "Rohan Mehra": take the surname too, or it stays readable
                m = _SURNAME.match(text, end)
                if m and m.group(1) not in _NOT_SURNAMES:
                    end = m.end()
            value = text[r.start:end]
            identity = None
            if kinds[r.entity_type] == "name":
                identity = self._by_name.get(normalise_name(value), "name:" + normalise_name(value))
            spans.append(Span(kinds[r.entity_type], r.start, end, identity))
        return sorted(spans, key=lambda s: s.start)
