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

    @property
    def content_hash(self) -> bytes:
        return content_hash(self.source_kind, self.thread_ref, self.author_handle, self.event_date, self.body)


def normalise_body(text: str) -> str:
    """What counts as 'the same' text: NFC, LF line endings, no trailing spaces per line."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def content_hash(source_kind: str, thread_ref: str, author: str, event_date: datetime, body: str) -> bytes:
    key = "\x1f".join([source_kind, thread_ref, author, event_date.isoformat(), normalise_body(body)])
    return hashlib.sha256(key.encode("utf-8")).digest()
