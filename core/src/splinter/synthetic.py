"""Synthetic Owner corpus (FR-8.4): fictional WhatsApp exports plus ground truth,
so every stage can run and be scored without real data.

Deterministic for a given seed. Names come from Faker's en_IN locale; message
templates are hand-written Hinglish/English with labelled spans, so Privacy
recall (FR-2.6) can be measured against `truth.json`.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from faker import Faker

CONSENT = ("none", "context-only", "full")

# {other} = another Counterpart's first name; {stranger} = a name in no chat (only
# general NER can catch it); {phone}, {email} = planted identifiers.
_OWNER_LINES = [
    ("kal milte hai? {other} bhi aa raha hai", ["name"]),
    ("sorry yaar, aaj nahi ho payega", []),
    ("call me on {phone} when free", ["phone"]),
    ("I'll send the deck to {email}", ["email"]),
    ("theek hai, done", []),
    ("met {stranger} at the gym today, nice guy", ["stranger"]),
    ("honestly I'm tired of this job, thinking of quitting", []),
]
_OWNER_VAULT_LINES = [
    ("doctor said my BP is high again, not telling anyone", "health"),
    ("I still haven't told my parents about the loan", "secret"),
    ("had way too many drinks again last night", "vice"),
]
_CP_LINES = [
    ("haan pakka, {other} ko bhi bol dena", ["name"]),
    ("arre kya hua? sab theek?", []),
    ("my number changed, new one is {phone}", ["phone"]),
    ("lol same", []),
    ("{stranger} se baat hui? wo bhi aayega", ["stranger"]),
]
_CP_SPECIAL_LINES = [
    ("I've been on antidepressants since March, don't tell anyone", "third_party_health"),
    ("my therapist thinks it's anxiety", "third_party_health"),
]


@dataclass
class Person:
    handle: str
    first_name: str
    role: str
    consent: str
    phone: str
    email: str


@dataclass
class TruthMessage:
    chat: str
    index: int
    author: str
    text: str
    spans: list[dict] = field(default_factory=list)  # {kind, value, start, end}
    label: str | None = None  # health | secret | vice | third_party_health
    employer: bool = False


def _fill(
    template: str, kinds: list[str], others: list[Person], who: Person, strangers: list[str], rng: random.Random
):
    values = {
        "other": rng.choice(others).first_name if others else "someone",
        "stranger": rng.choice(strangers),
        "phone": who.phone,
        "email": who.email,
    }
    text = template.format(**values)
    spans = []
    for kind, key in (("name", "other"), ("stranger", "stranger"), ("phone", "phone"), ("email", "email")):
        if kind in kinds:
            start = text.index(values[key])
            spans.append({"kind": kind, "value": values[key], "start": start, "end": start + len(values[key])})
    return text, spans


def generate(out_dir: Path, *, seed: int = 0, counterparts: int = 6, messages_per_chat: int = 40) -> dict:
    """Write one iOS-format chat per Counterpart (plus one employer chat) and truth.json."""
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    strangers = [fake.unique.first_name() for _ in range(8)]
    out_dir.mkdir(parents=True, exist_ok=True)

    owner = Person("Owner Synth", "Synth", "owner", "full", fake.phone_number(), fake.email())
    people = []
    for i in range(counterparts):
        first = fake.unique.first_name()
        role = ["friend", "friend", "family", "colleague", "counsellor", "friend"][i % 6]
        people.append(Person(f"{first} {fake.last_name()}", first, role, CONSENT[i % 3], fake.phone_number(), fake.email()))

    truth: list[TruthMessage] = []
    chats = [(p, False) for p in people] + [(people[3], True)]  # last: an employer chat with the colleague
    start = datetime(2021, 1, 4, 9, 0)
    for chat_no, (cp, employer) in enumerate(chats):
        chat = f"WhatsApp Chat - {cp.handle}" + (" (work)" if employer else "")
        others = [p for p in people if p is not cp]
        when = start + timedelta(days=chat_no * 30)
        lines = [f"[{when:%d/%m/%Y, %H:%M:%S}] {cp.handle}: ‎Messages and calls are end-to-end encrypted."]
        for i in range(messages_per_chat):
            when += timedelta(hours=rng.randint(1, 72), minutes=rng.randint(0, 59))
            from_owner = rng.random() < 0.5
            label = None
            if from_owner and rng.random() < 0.1:
                (text, label), spans = rng.choice(_OWNER_VAULT_LINES), []
            elif not from_owner and rng.random() < 0.1:
                (text, label), spans = rng.choice(_CP_SPECIAL_LINES), []
            else:
                template, kinds = rng.choice(_OWNER_LINES if from_owner else _CP_LINES)
                text, spans = _fill(template, kinds, others, owner if from_owner else cp, strangers, rng)
            author = owner.handle if from_owner else cp.handle
            lines.append(f"[{when:%d/%m/%Y, %H:%M:%S}] {author}: {text}")
            truth.append(TruthMessage(chat, i, author, text, spans, label, employer))
        (out_dir / f"{chat}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "seed": seed,
        "owner": asdict(owner),
        "counterparts": [asdict(p) for p in people],
        "messages": [asdict(m) for m in truth],
    }
    (out_dir / "truth.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest
