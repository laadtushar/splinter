from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from ..ingestion.model import RawRecord, content_hash
from .detect import Detector
from .pseudonyms import Pseudonymiser, normalise_name

ConsentStatus = Literal["none", "context-only", "full"]
_PLACEHOLDER = {"phone": "<phone>", "email": "<email>"}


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


@dataclass
class PrivacyReport:
    records_written: int = 0
    dropped_by_consent: int = 0
    spans_replaced: dict[str, int] = field(default_factory=lambda: {"name": 0, "phone": 0, "email": 0})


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
) -> PrivacyReport:
    """Pseudonymise and apply Consent status (FR-2.1, 2.2).

    `consent` is keyed by contact identity; a Counterpart with no entry is treated as "none".
    none → their messages are dropped (only the Owner's side remains); context-only → kept,
    not quotable, not trainable; full → kept and quotable, still not trainable (Voice trains
    on the Owner's own turns only)."""
    report = PrivacyReport()
    handle_identity = {normalise_name(c.handle): c.identity for c in detector.contacts}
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
        text = pseudonymise(r.body, detector, pseudonyms, report)
        thread = pseudonymise(r.thread_ref, detector, pseudonyms, report)
        write(RecordOut(r.source_kind, r.event_date, author, thread, text, quotable, trainable,
                        content_hash(r.source_kind, thread, author, r.event_date, text, r.ordinal)))
        report.records_written += 1
    return report
