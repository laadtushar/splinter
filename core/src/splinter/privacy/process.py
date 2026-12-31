from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from ..ingestion.model import RawRecord, content_hash
from .detect import Detector
from .judge import Judge
from .pseudonyms import Pseudonymiser, normalise_name
from .sensitive import KINDS_ORDER, SHIPPED, Kind, WordLists, classify, looks_like_credential

ConsentStatus = Literal["none", "context-only", "full"]
_PLACEHOLDER = {"phone": "<phone>", "email": "<email>", "address": "<address>"}
# every placeholder a Record's text may hold; `process` drops a message with a credential, so the last one is another importer's
PLACEHOLDERS = (*_PLACEHOLDER.values(), "<password removed>")


@dataclass(frozen=True)
class RecordOut:
    """What Privacy hands the Record store (RecordIn in the design): no real identifiers."""

    source_kind: str
    event_date: datetime
    author: str  # "owner" or a Pseudonym
    thread: str  # Pseudonym-based thread label
    text: str
    quotable: bool
    trainable: bool
    content_hash: bytes


@dataclass(frozen=True)
class VaultItem:
    """An Owner Record routed to the Vault (FR-2.4): never retrievable under a Grant, never
    trained on. Counterparts are pseudonymised here too, so a Vault leak names no one."""

    kinds: tuple[Kind, ...]
    event_date: datetime
    thread: str
    text: str
    content_hash: bytes


@dataclass
class PrivacyReport:
    records_written: int = 0
    vault_items: int = 0
    dropped_by_consent: int = 0
    dropped_by_rule: int = 0
    spans_replaced: dict[str, int] = field(default_factory=lambda: {"name": 0, "phone": 0, "email": 0, "address": 0})


def pseudonymise(text: str, detector: Detector, pseudonyms: Pseudonymiser, report: PrivacyReport) -> str:
    out, last = [], 0
    for s in detector.find(text):
        out.append(text[last:s.start])
        out.append(pseudonyms.for_identity(s.identity) if s.kind == "name" else _PLACEHOLDER[s.kind])
        report.spans_replaced[s.kind] += 1
        last = s.end
    out.append(text[last:])
    return "".join(out)


def process(
    records: Iterable[RawRecord],
    *,
    detector: Detector,
    pseudonyms: Pseudonymiser,
    consent: Mapping[str, ConsentStatus],
    write: Callable[[RecordOut], None],
    vault: Callable[[VaultItem], None],
    judge: Judge | None = None,
    words: WordLists = SHIPPED,
) -> PrivacyReport:
    """Pseudonymise, apply Consent status and route sensitive content (FR-2.1 to 2.4).

    Sensitive content (health, secrets, vices, dating): with a `judge`, a message is sensitive
    if the judge marks it after reading its whole thread (`judge.py`); without one, if the
    word list in `sensitive.py` matches it. The judge replaces the list rather than adding to
    it: in seven real chats, none of the 32 list hits that neither of two Claude judges
    flagged was sensitive (each named a topic, such as a degree subject or a drink at an
    event), and in the Owner's professional writing such hits would move 121 of their own
    paragraphs into the Vault (docs/RESEARCH_LOG.md, 2026-12-06). The Owner's goes to `vault`, never to `write`; a
    Counterpart's is dropped, because it is their special-category data and the Owner cannot
    consent for them. `words` are the word lists in use (a language pack's, for somebody who writes another language).

    `consent` is keyed by contact identity; a Counterpart with no entry is treated as "none".
    none → their messages are dropped (only the Owner's side remains); context-only → kept,
    not quotable, not trainable; full → kept and quotable, still not trainable (Voice trains
    on the Owner's own turns only).

    With a judge, all records are read before any is written, because a message's verdict
    depends on the messages after it."""
    report = PrivacyReport()
    handle_identity = {normalise_name(c.handle): c.identity for c in detector.contacts}
    kept: list[tuple[RawRecord, str, bool, bool, str, str]] = []
    for r in records:
        if r.author_role == "owner":
            author, quotable, trainable = "owner", True, bool(r.body.strip())
        else:
            identity = handle_identity.get(normalise_name(r.author_handle), "name:" + normalise_name(r.author_handle))
            status = consent.get(identity, "none")
            if status == "none":
                report.dropped_by_consent += 1
                continue
            author, quotable, trainable = pseudonyms.for_identity(identity), status == "full", False
        if looks_like_credential(r.body, words):
            report.dropped_by_rule += 1
            continue
        text = pseudonymise(r.body, detector, pseudonyms, report)
        thread = pseudonymise(r.thread_ref, detector, pseudonyms, report)
        kept.append((r, author, quotable, trainable, text, thread))

    judged: list[tuple[Kind, ...]] = [() for _ in kept]
    if judge is not None:
        by_thread: dict[str, list[int]] = {}
        for n, (_, _, _, _, _, thread) in enumerate(kept):
            by_thread.setdefault(thread, []).append(n)
        for idx in by_thread.values():
            verdicts = judge([(kept[n][1], kept[n][4]) for n in idx])
            if len(verdicts) != len(idx):
                raise ValueError(f"judge returned {len(verdicts)} verdicts for {len(idx)} messages")
            for n, v in zip(idx, verdicts):
                judged[n] = v

    used: set[bytes] = set()

    def new_hash(r: RawRecord, author: str, text: str, thread: str) -> bytes:
        """The parsers' ordinal tells apart repeats of the same raw text. Two different raw texts can become the same
        text here (two addresses sent in one minute are both `<email>`), so the next free ordinal is taken."""
        n = r.ordinal
        while (h := content_hash(r.source_kind, thread, author, r.event_date, text, n)) in used:
            n += 1
        used.add(h)
        return h

    for (r, author, quotable, trainable, text, thread), verdict in zip(kept, judged):
        found = verdict if judge is not None else classify(r.body, words)
        kinds = tuple(k for k in KINDS_ORDER if k in found)
        if kinds and r.author_role != "owner":
            report.dropped_by_rule += 1
            continue
        if kinds:
            vault(VaultItem(kinds, r.dated or r.event_date, thread, text,
                            new_hash(r, author, text, thread)))
            report.vault_items += 1
            continue
        write(RecordOut(r.source_kind, r.dated or r.event_date, author, thread, text, quotable, trainable,
                        new_hash(r, author, text, thread)))
        report.records_written += 1
    return report
