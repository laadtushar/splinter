"""Parser seam: each Source format is one adapter with detect() and parse()."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import tzinfo
from pathlib import Path
from typing import Protocol

from ..model import RawRecord


class ParseError(Exception):
    """A single item could not be parsed; the rest of the export continues."""


class Parser(Protocol):
    source_kind: str

    def detect(self, path: Path) -> bool: ...

    def parse(
        self, path: Path, owner_handles: frozenset[str], tz: tzinfo
    ) -> Iterator[RawRecord | ParseError]: ...


def registry() -> list[Parser]:
    from .calls import CallTranscriptParser
    from .documents import DocumentsParser
    from .elicitation import ElicitationParser
    from .gmail import GmailMboxParser
    from .instagram import InstagramParser
    from .linkedin import LinkedInParser
    from .whatsapp import WhatsAppParser

    return [CallTranscriptParser(), WhatsAppParser(), InstagramParser(), LinkedInParser(), DocumentsParser(), GmailMboxParser(), ElicitationParser()]
