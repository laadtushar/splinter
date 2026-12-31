"""Layered identifier detection on Presidio (MIT): contact dictionary, phone and email
recognisers, postal addresses by postcode, PIN or ZIP (`address.py`), links to a person's LinkedIn
or Instagram page, and optionally spaCy NER for names outside the dictionary.

spaCy's English NER mislabels common Hinglish words ("kal", "haan pakka") as PERSON,
so NER is off by default and switched on only where measurement shows it pays."""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

import phonenumbers
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider, NoOpNlpEngine
from presidio_analyzer.predefined_recognizers import EmailRecognizer, PhoneRecognizer

from .address import find_addresses
from .pseudonyms import normalise_name

CONTACT = "CONTACT"
# A capitalised word right after a known first name is taken as its surname. Honorifics
# are not. The span gets its own identity unless the full name is a known alias, so
# "Rohan Kapoor" is not merged with the contact "Rohan".
_SURNAME = re.compile(r" ([A-Z][a-z]{2,})\b")
_NOT_SURNAMES = frozenset({"Bhai", "Bhaiya", "Sir", "Ji", "Bro", "Didi", "Uncle", "Aunty", "Ka", "Ko", "Ke", "Ki", "Se", "Ne"})
# A contact's own name word joined to their mention by spaces, a line break, a hyphen,
# "_" or "." ("Neha\nVerma", "neha-verma-4a5b" in a file name) is part of the mention.
_JOINED_WORD = re.compile(r"[ \t\n\-_.]{1,3}([^\W\d_]+)")
# A link to somebody's own page names them as surely as their name does, so the whole page name is hidden. The
# Instagram paths left out lead to a post or a feature, not to a person.
_PROFILE = re.compile(r"(?:linkedin\.com/(?:in|pub)|instagram\.com(?!/(?:p|reels?|tv|stories|explore|accounts|direct)\b))"
                      r"/([^\s/?#&\"'<>()\[\],;]*[^\s/?#&\"'<>()\[\],;.])", re.IGNORECASE)
# A contact name that is also an everyday word is that word when written in lowercase
# ("I will come", "sara din"), unless the contact's own surname follows it. Capitalised,
# it is still taken as the name, sentence starts included: over-hiding, not a leak.
_COMMON_WORDS = frozenset({
    "will", "may", "june", "april", "august", "mark", "bill", "hope", "faith", "grace", "joy",
    "rose", "dawn", "sunny", "rich", "frank", "guy", "ray", "max", "art", "buddy", "chase",
    "summer", "sky", "pat", "sara", "sona", "chanda", "raja", "rani", "pyaar", "khushi", "bharat", "dee",
})
_DATE = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$|^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}$")


def region_code(text: str) -> str:
    """`text` as an ISO 3166-1 two-letter country code: the type of a command's `--region`."""
    code = text.strip().upper()
    if code not in phonenumbers.SUPPORTED_REGIONS:
        raise argparse.ArgumentTypeError(f"{text!r} is not an ISO two-letter country code (the United Kingdom is GB)")
    return code


def _plausible_phone(value: str, regions: tuple[str, ...]) -> bool:
    """POSSIBLE leniency also matches PIN codes and dates; keep 10+ digit non-dates. Indian and British numbers are that
    long as written, but other countries write shorter local ones (Spain: 9 digits), so a shorter number is kept too when
    it has a full length of one of the other `regions`."""
    digits = sum(ch.isdigit() for ch in value)
    if _DATE.match(value.strip()):
        return False
    return digits >= 10 or digits >= 7 and any(_full_length(value, r) for r in regions if r not in ("IN", "GB"))


def _full_length(value: str, region: str) -> bool:
    try:
        number = phonenumbers.parse(value, region)
    except phonenumbers.NumberParseException:
        return False
    return phonenumbers.is_possible_number_with_reason(number) == phonenumbers.ValidationResult.IS_POSSIBLE


@dataclass(frozen=True)
class Contact:
    """A known Counterpart: their handle as it appears in exports and other names for them."""

    handle: str
    aliases: tuple[str, ...] = ()

    @property
    def identity(self) -> str:
        return "contact:" + normalise_name(self.handle)

    def names(self) -> tuple[str, ...]:
        """The handle, its first word, every run of two or more of its words ("Neha Verma"
        in "Tinu Neha Verma") and the aliases."""
        words = self.handle.split()
        runs = [" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 2, len(words) + 1)]
        return tuple(dict.fromkeys([self.handle, words[0] if words else self.handle, *runs, *self.aliases]))

    def words(self) -> frozenset[str]:
        """Every word of every name, normalised: the words that may follow a mention of them."""
        return frozenset(w for n in (self.handle, *self.aliases) for w in normalise_name(n).split())


@dataclass(frozen=True)
class Span:
    kind: str  # name | phone | email | address
    start: int
    end: int
    identity: str | None  # contact identity, "name:<n>" for other people, None otherwise


class Detector:
    def __init__(self, contacts: list[Contact], *, use_ner: bool = False, ner_threshold: float = 0.85,
                 phone_regions: tuple[str, ...] = ("IN", "GB"), own_profiles: Iterable[str] = ()):
        """`phone_regions`: the countries (ISO 3166-1) whose local phone numbers and street addresses are looked for.
        `own_profiles`: the page names in links to the Owner's own profiles, which stay readable."""
        self.contacts = contacts
        self._own_profiles = {p.lower() for p in own_profiles}
        self.use_ner = use_ner
        self.ner_threshold = ner_threshold
        self._phone_regions = phone_regions
        self._by_name = {normalise_name(n): c.identity for c in contacts for n in c.names()}
        # every contact a name can mean, with their words: "Neha" may be Neha Verma or Neha Rao
        self._meanings: dict[str, list[tuple[str, frozenset[str]]]] = {}
        for c in contacts:
            for n in c.names():
                self._meanings.setdefault(normalise_name(n), []).append((c.identity, c.words()))

    @cached_property
    def _engine(self) -> AnalyzerEngine:
        registry = RecognizerRegistry(supported_languages=["en"])
        registry.add_recognizer(EmailRecognizer())
        # leniency 0 = POSSIBLE: an invalid-but-plausible number is still identifying
        registry.add_recognizer(PhoneRecognizer(supported_regions=self._phone_regions, leniency=0))
        names = sorted({n for c in self.contacts for n in c.names()}, key=len, reverse=True)
        if names:
            registry.add_recognizer(PatternRecognizer(supported_entity=CONTACT, deny_list=names))
        # without an engine Presidio downloads en_core_web_lg (400 MB) at first use; nothing here reads what it returns
        nlp = NoOpNlpEngine(models=[{"lang_code": "en", "model_name": ""}])
        if self.use_ner:
            from presidio_analyzer.predefined_recognizers import SpacyRecognizer

            registry.add_recognizer(SpacyRecognizer(supported_entities=["PERSON"]))
            nlp = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
            }).create_engine()
        return AnalyzerEngine(registry=registry, nlp_engine=nlp, supported_languages=["en"])

    def _whose_page(self, page: str) -> str:
        """The contact a page name is made of ("neha-verma-4a5b"), else a person of its own."""
        words = [normalise_name(w) for w in re.split(r"[-_.]", page) if w and not any(ch.isdigit() for ch in w)]
        for name in (normalise_name(page), " ".join(words)):
            if name in self._by_name:
                return self._by_name[name]
        return "name:" + normalise_name(page)

    def find(self, text: str) -> list[Span]:
        kinds = {"EMAIL_ADDRESS": "email", "PHONE_NUMBER": "phone", CONTACT: "name", "PERSON": "name"}
        wanted = [k for k in kinds if k != "PERSON" or self.use_ner]
        results = self._engine.analyze(text, language="en", entities=wanted)
        # a postal address is replaced whole, names and numbers inside it included
        spans: list[Span] = [Span("address", a, b, None) for a, b in find_addresses(text, self._phone_regions)]
        for m in _PROFILE.finditer(text):
            if m.group(1).lower() not in self._own_profiles and not any(m.start(1) < s.end and s.start < m.end(1) for s in spans):
                spans.append(Span("name", m.start(1), m.end(1), self._whose_page(m.group(1))))
        # strongest first: dictionary and pattern hits beat NER; then longer beats shorter
        rank = {CONTACT: 0, "EMAIL_ADDRESS": 0, "PHONE_NUMBER": 1, "PERSON": 2}
        for r in sorted(results, key=lambda r: (rank[r.entity_type], -(r.end - r.start))):
            if r.entity_type == "PERSON" and r.score < self.ner_threshold:
                continue
            if r.entity_type == "PHONE_NUMBER" and not _plausible_phone(text[r.start:r.end], self._phone_regions):
                continue
            if any(r.start < s.end and s.start < r.end for s in spans):
                continue
            end = r.end
            identity = None
            if r.entity_type == CONTACT:
                # the next word decides which contact a shared name is, then their words extend it
                meanings = self._meanings.get(normalise_name(text[r.start:end]), [])
                while m := _JOINED_WORD.match(text, end):
                    word = normalise_name(m.group(1))
                    taken = [(i, w) for i, w in meanings if word in w]
                    if not taken:
                        break
                    meanings, end = taken, m.end()
                if end > r.end:
                    identity = meanings[0][0]  # their own surname: still them
                elif text[r.start:end].islower() and normalise_name(text[r.start:end]) in _COMMON_WORDS:
                    continue  # "will", not Will
                else:  # "Rohan Mehra": take an unknown surname too, or it stays readable
                    m = _SURNAME.match(text, end)
                    if m and m.group(1) not in _NOT_SURNAMES:
                        end = m.end()
            value = text[r.start:end]
            if kinds[r.entity_type] == "name" and identity is None:
                identity = self._by_name.get(normalise_name(value), "name:" + normalise_name(value))
            spans.append(Span(kinds[r.entity_type], r.start, end, identity))
        return sorted(spans, key=lambda s: s.start)
