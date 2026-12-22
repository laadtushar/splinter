"""The per-chat consent gate for chat sources (whatsapp, instagram, linkedin, calls).

`--exclude` for these sources is a JSON file naming the chats the Owner leaves out. It is required: a chat source
run without it is refused, and an empty file (no bytes, or `[]`) means "no exclusions". Format, one object per chat:

    [{"source": "instagram", "thread": "janedoe_123", "reason": "not consented", "timestamp_ms": 1766200000000}]

  source        one of whatsapp, instagram, linkedin, calls (entries for other sources in the same file are ignored)
  thread        the chat's name as the export gives it: the Instagram thread folder (or the last part of its
                `thread_path`), the WhatsApp or call file name without its extension, the LinkedIn CONVERSATION ID.
                Compared in NFC, case-insensitively.
  reason        why it is left out (required, so the file records a decision, not just a list). Never copied to any
                output: only counts leave this module.
  timestamp_ms  optional integer, when the exclusion was recorded; validated, not used for matching.

Fail closed: a malformed file, an unknown source, or an entry for this source that matches no chat in the input
(a misspelt name would otherwise import the very chat it was meant to leave out) is an error and nothing is written.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

CHAT_SOURCES = ("whatsapp", "instagram", "linkedin", "calls")


class ExclusionError(ValueError):
    pass


def _key(name: str) -> str:
    return unicodedata.normalize("NFC", name).strip().casefold()


@dataclass
class ChatExclusions:
    """The entries for one source; `matches` marks an entry used so unused ones can be refused."""

    source: str
    entries: dict[str, int] = field(default_factory=dict)  # normalised thread -> number of entries naming it
    used: set[str] = field(default_factory=set)

    def matches(self, *names: str) -> bool:
        hit = [k for k in (_key(n) for n in names if n) if k in self.entries]
        self.used.update(hit)
        return bool(hit)

    def unmatched(self) -> int:
        return sum(n for k, n in self.entries.items() if k not in self.used)

    def __len__(self) -> int:
        return sum(self.entries.values())


def load_chat_exclusions(path: Path, source: str) -> ChatExclusions:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise ExclusionError(f"cannot read the exclusion file: {type(exc).__name__}") from exc
    out = ChatExclusions(source)
    if not text.strip():
        return out
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ExclusionError("the exclusion file for a chat source must be a JSON list (or empty)") from exc
    if not isinstance(data, list):
        raise ExclusionError("the exclusion file must be a JSON list of objects")
    for i, e in enumerate(data):
        if not isinstance(e, dict):
            raise ExclusionError(f"exclusion {i}: not an object")
        src, thread, reason, ts = e.get("source"), e.get("thread"), e.get("reason"), e.get("timestamp_ms")
        if src not in CHAT_SOURCES:
            raise ExclusionError(f"exclusion {i}: 'source' must be one of {', '.join(CHAT_SOURCES)}")
        if not (isinstance(thread, str) and thread.strip()):
            raise ExclusionError(f"exclusion {i}: 'thread' must be a non-empty string")
        if not (isinstance(reason, str) and reason.strip()):
            raise ExclusionError(f"exclusion {i}: 'reason' must be a non-empty string")
        if ts is not None and not (type(ts) is int and ts >= 0):
            raise ExclusionError(f"exclusion {i}: 'timestamp_ms' must be a non-negative integer")
        if src == source:
            k = _key(thread)
            out.entries[k] = out.entries.get(k, 0) + 1
    return out
