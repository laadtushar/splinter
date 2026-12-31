"""Instagram DM thread from Meta's "Download your information" export (JSON).

A thread is a folder (inbox/<name>_<id>/) holding message_1.json, message_2.json, ...;
each file has "participants", "messages", "title" and "thread_path". Messages run
newest-first across the files and carry "timestamp_ms" (a true instant, UTC).

Meta writes text as UTF-8 bytes stored as Latin-1 code points ("cafÃ©"), so names and
text are re-decoded before anything else looks at them.

Known limit: the system lines below are matched in English only, as with WhatsApp.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, tzinfo
from pathlib import Path

from ..model import RawRecord, author_role, normalise_body
from . import ParseError

_MAX_BYTES = 50 * 1024 * 1024
_FIRST = "message_1.json"
_PART = re.compile(r"message_(\d+)\.json")
# Media kinds Meta attaches to a message; kept visible through `attachments`.
_ATTACH_KEYS = ("photos", "videos", "audio_files", "gifs", "sticker", "files", "share")
# Export furniture, not what anyone typed: removed from the body so the Voice model never
# learns it. A message left with no body and no media is dropped.
_SYSTEM = re.compile(
    r"^(?:.* sent an attachment\.|(?:Liked|.* liked) a message|(?:Reacted|.* reacted) .* to your message|.* shared a story\.?"
    r"|You sent an attachment\.|Audio call ended|Video chat ended|Missed (?:audio|video) call"
    r"|.*started a (?:video|audio) chat|.* missed a (?:video|audio) chat"
    r"|You changed the theme to .*|You added .* to the group\.|You requested .*'s location\."
    r"|You can now call each other and see information such as .*)$"
)


def _fix(text: str) -> str:
    """Undo Meta's mojibake; text that was never mis-encoded comes back unchanged."""
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _thread_dir(path: Path) -> Path | None:
    if path.is_dir() and (path / _FIRST).is_file():
        return path
    if path.is_file() and path.name == _FIRST:
        return path.parent
    return None


def _parts(folder: Path) -> list[Path]:
    """message_1.json, message_2.json, ... in number order (newest file first)."""
    found = [(int(m.group(1)), p) for p in folder.iterdir() if (m := _PART.fullmatch(p.name))]
    return [p for _, p in sorted(found)]


def _ms(message: dict) -> int:
    try:
        return int(message["timestamp_ms"])
    except (KeyError, TypeError, ValueError):
        return 0  # reported as a ParseError when the message is reached


class InstagramParser:
    source_kind = "instagram"

    def detect(self, path: Path) -> bool:
        folder = _thread_dir(path)
        if folder is None:
            return False
        try:
            data = json.loads((folder / _FIRST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return isinstance(data, dict) and "participants" in data and "messages" in data

    def parse(self, path: Path, owner_handles: frozenset[str], tz: tzinfo) -> Iterator[RawRecord | ParseError]:
        folder = _thread_dir(path)
        if folder is None:
            yield ParseError(f"{path.name}: not an Instagram thread folder")
            return
        messages: list[tuple[Path, str, dict]] = []
        for part in _parts(folder):
            try:
                if part.stat().st_size > _MAX_BYTES:
                    raise ValueError(f"larger than {_MAX_BYTES} bytes")
                data = json.loads(part.read_text(encoding="utf-8"))
                thread = str(data.get("thread_path") or folder.name)
                for m in data["messages"]:
                    if isinstance(m, dict):
                        messages.append((part, thread, m))
                    else:
                        yield ParseError(f"{part.name}: message is not an object")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                yield ParseError(f"{part.name}: {type(exc).__name__}: {exc}")
        # Files and messages are newest-first; reversing keeps same-ms messages in the order
        # they were sent, and the stable sort puts the whole thread in time order.
        messages.reverse()
        messages.sort(key=lambda item: _ms(item[2]))
        seen: Counter[tuple] = Counter()
        for part, thread, m in messages:
            try:
                author = _fix(str(m["sender_name"]))
                when = datetime.fromtimestamp(int(m["timestamp_ms"]) / 1000, tz)
            except (KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
                yield ParseError(f"{part.name}: {type(exc).__name__}: {exc}")
                continue
            text = normalise_body(_fix(m.get("content") or ""))
            if _SYSTEM.fullmatch(text):
                text = ""
            attachments = tuple(k for k in _ATTACH_KEYS if m.get(k))
            if not text and not attachments:
                continue  # "Liked a message", call notices, unsent messages
            key = (thread, author, when, text)
            seen[key] += 1
            yield RawRecord(
                source_kind=self.source_kind,
                source_ref=str(part),
                event_date=when,
                author_role=author_role(author, owner_handles),
                author_handle=author,
                thread_ref=thread,
                body=text,
                attachments=attachments,
                ordinal=seen[key] - 1,
            )
