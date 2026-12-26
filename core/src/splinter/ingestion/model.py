from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

AuthorRole = Literal["owner", "counterpart"]


@dataclass(frozen=True)
class RawRecord:
    """One parsed item before Privacy processing. Mirrors staging.raw_record."""

    source_kind: str
    source_ref: str
    event_date: datetime  # timezone-aware; never the export or ingest time
    author_role: AuthorRole
    author_handle: str
    thread_ref: str
    body: str
    attachments: tuple[str, ...] = field(default=())
    # Position among Records with the same thread, author, event_date and body. Exports with
    # minute-precision times (Android WhatsApp) repeat that key for real, distinct messages
    # ("ok" twice, three photos in one minute); the ordinal keeps them apart while a
    # re-import of the same export still reproduces the same hashes.
    ordinal: int = 0
    # Who else the Record was written to (an email's recipients), as raw handles for Privacy to
    # pseudonymise; never written out as they are, and not part of the hash.
    counterparts: tuple[str, ...] = field(default=(), compare=False)
    # The time the Record carries, when it is not `event_date`. `event_date` stays the date the source printed, which the
    # hash is made from. A chat export that prints minutes only gets the order inside the minute (WhatsApp parser), and a
    # document is dated by its last change, because its text may hold anything written until then.
    dated: datetime | None = None

    @property
    def content_hash(self) -> bytes:
        return content_hash(self.source_kind, self.thread_ref, self.author_handle, self.event_date, self.body, self.ordinal)


def normalise_body(text: str) -> str:
    """What counts as 'the same' text: NFC, LF line endings, no trailing spaces per line."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def content_hash(source_kind: str, thread_ref: str, author: str, event_date: datetime, body: str, ordinal: int = 0) -> bytes:
    key = "\x1f".join([source_kind, thread_ref, author, event_date.isoformat(), normalise_body(body), str(ordinal)])
    return hashlib.sha256(key.encode("utf-8")).digest()


def author_role(handle: str, owner_handles: frozenset[str]) -> AuthorRole:
    """Whether an export's author handle is the Owner's. Compared in NFC, because exports
    spell the same name in different Unicode forms (Instagram writes the precomposed
    Devanagari "\u095c"; a handle typed by hand is usually decomposed)."""
    nfc = unicodedata.normalize("NFC", handle)
    return "owner" if any(unicodedata.normalize("NFC", h) == nfc for h in owner_handles) else "counterpart"
