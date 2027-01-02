"""WhatsApp single-chat export (.txt or iOS .zip), via whatstk.

whatstk (GPL-3.0-only, https://github.com/lucasrodes/whatstk) detects ~96 header
layouts, decides day/month order per chat, folds multi-line messages and labels
system notices. GPL is fine while Splinter runs only on our servers; shipping a
client that bundles this module would need a different parser.

Known limit (whatstk docs): continuation lines are unmarked, so a participant can
type a line shaped like another person's header and it parses as theirs. Records
from chats are therefore never treated as proof of who said what (agent-security.md).
"""

from __future__ import annotations

import re
import tempfile
import zipfile
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timedelta, tzinfo
from pathlib import Path

from whatstk import df_from_whatsapp
from whatstk.whatsapp.auto_header import extract_header_from_text

from ..model import RawRecord, author_role, normalise_body
from . import ParseError

_MAX_BYTES = 50 * 1024 * 1024
_ATTACH_MARKERS = ("<attached:", "(file attached)", "<Media omitted>")
_PLACEHOLDER = "placeholder"  # in `attachments`: WhatsApp wrote this message in place of what was sent
# What WhatsApp writes itself is not what anyone typed: it is removed from the body, so the Voice model never learns it. A message
# left with nothing stays, empty, as a photo does.
#
# The iPhone starts its own text with a left-to-right mark, whatever its language ("\u200eimagen omitida"; the rule is WeClone's, which reads
# the same exports to train a model on somebody's chats). whatstk deletes those marks, so they reach it as this private character.
_MARK = "\ue000"
_HEADER_MARK = re.compile(r"^\u200e+(?=\[?\d)|(?<=\] )\u200e", re.MULTILINE)
_MARKED = re.compile(rf"^ *{_MARK}.*$|^.+ • {_MARK}.*$|\s*{_MARK}(?:<[^<>\n]*>|[\w ]{{1,20}} omitted$)", re.MULTILINE)
_FURNITURE = re.compile(r"<attached: [^>]*>|<Media omitted>|\s*<This message was edited>")
# Android marks nothing. These are known by their form where it is the same in every language, else by the English words:
# a file's name and "(file attached)", with a caption below it, or a whole message.
_FILE = re.compile(r"^(?:[A-Z]{3}-\d{8}-WA\d+\.\w+ \([^()\n]+\)|[^\n]+ \(file attached\))$", re.MULTILINE)
_WHOLE = re.compile(r"<[^<>\n]+>|null|live location shared|[^\s:：]{1,20}[:：] ?https://maps\.google\.com/\?q=\S+"
                    r"|Waiting for this message(?:\. This may take a while\.)?|You received a view once \w+(?: \w+)?\. For added .*")
# In 1:1 iOS chats these notices carry the other person's name, so whatstk's
# message_type cannot label them system. In another language an iPhone's become empty messages, and Android's stay
# as if they had been typed, except "message deleted" in the languages of `_DELETED`.
_NOTICE_PREFIXES = (
    "Messages and calls are end-to-end encrypted",
    "Messages to this chat and calls are now secured",
    "This message was deleted",
    "You deleted this message",
    "Missed voice call",
    "Missed video call",
    "Your security code with",
    "Disappearing messages",
)
# "This message was deleted" and "You deleted this message" in Hindi, Marathi and Spanish, older wordings included. Only a message that
# is nothing else counts, with or without a full stop. The words are WhatsApp's own, from its string tables as collected in
# https://github.com/starkdmi/whats_json (`lib/src/patterns.dart`, `deleted` and `youDeleted`; GPL-3.0, no code taken) and as shipped in its
# KaiOS app (https://github.com/Manjit2003/whatsapp-kaios, `langs/`). Both read on 2027-01-02.
_DELETED = frozenset({
    "यह मैसेज डिलीट कर दिया गया है", "आपने यह मैसेज डिलीट किया", "यह मैसेज मिटा दिया गया", "यह मैसेज मिटाया गया", "आपने यह मैसेज मिटाया",
    "यह संदेश मिटाया गया", "आपने यह संदेश मिटाया",
    "हा मेसेज हटवण्यात आला", "हा मेसेज हटविण्यात आला", "तुम्ही हा मेसेज हटवला", "हा संदेश हटविण्यात आला होता", "आपण हा संदेश हटविलात",
    "Se eliminó este mensaje", "Este mensaje fue eliminado", "Eliminaste este mensaje",
})


def _read_text(path: Path, limit: int | None = None) -> str:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            name = next((n for n in zf.namelist() if n.lower().endswith(".txt")), None)
            data = zf.read(name) if name else b""
    elif path.suffix.lower() == ".txt":
        with path.open("rb") as fh:
            data = fh.read() if limit is None else fh.read(limit)
    else:
        return ""
    # Android writes U+202F before "am"/"pm"; whatstk's 12-hour layouts expect a plain space.
    return (data if limit is None else data[:limit]).decode("utf-8-sig", "replace").replace("\u202f", " ")


def _typed(body: str) -> str:
    """The body without what WhatsApp wrote itself."""
    text = _FILE.sub("", _FURNITURE.sub("", _MARKED.sub("", body))).replace(_MARK, "").strip()
    return "" if _WHOLE.fullmatch(text) else text


def _header(text: str) -> str | None:
    """The chat's header layout. A continuation line that starts with ": " gives whatstk
    (0.10) an empty possible header, and the IndexError it raises on that aborts detection
    for the whole chat, so such lines are left out; they can never be headers."""
    return extract_header_from_text("\n".join(line for line in text.split("\n") if not line.startswith(":")))


class WhatsAppParser:
    source_kind = "whatsapp"

    def detect(self, path: Path) -> bool:
        try:
            return _header(_read_text(path, 8192)) is not None
        except (OSError, zipfile.BadZipFile):
            return False

    def parse(self, path: Path, owner_handles: frozenset[str], tz: tzinfo) -> Iterator[RawRecord | ParseError]:
        try:
            if path.stat().st_size > _MAX_BYTES:
                raise ValueError(f"larger than {_MAX_BYTES} bytes")
            text = _read_text(path)
            hformat = _header(text)
            if hformat is None:
                raise ValueError("no WhatsApp header layout found")
            with tempfile.TemporaryDirectory() as tmp:
                chat = Path(tmp) / "chat.txt"
                marked = _HEADER_MARK.sub("", text).replace("\u200e", _MARK)
                chat.write_text(marked, encoding="utf-8", newline="\n")  # as it is: Windows would make CR CR LF of a CRLF, two line ends
                df = df_from_whatsapp(str(chat), hformat=hformat, message_type=True,  # noqa: experimental flag, pinned <0.11
                                      max_size=_MAX_BYTES)
        except Exception as exc:  # whatstk raises several types for unreadable chats
            yield ParseError(f"{path.name}: {type(exc).__name__}: {exc}")
            return
        thread = path.stem
        seen: Counter[tuple] = Counter()
        at: Counter[datetime] = Counter()
        for row in df.itertuples(index=False):
            if row.message_type != "user":
                continue  # "Messages are end-to-end encrypted", "X added Y"
            body, author = str(row.message), str(row.username).replace(_MARK, "")
            unmarked = body.lstrip(f"{_MARK} ")
            if unmarked.startswith(_NOTICE_PREFIXES) or normalise_body(unmarked).rstrip(".") in _DELETED:
                continue
            when = row.date.to_pydatetime().replace(tzinfo=tz)
            text = _typed(body)
            key = (author, when, normalise_body(text))
            seen[key] += 1
            # Android prints minutes only: one millisecond more for each message keeps the export's own order, so the
            # answer to a message is never read as coming before it.
            dated = when + timedelta(milliseconds=at[when]) if at[when] else None
            at[when] += 1
            yield RawRecord(
                source_kind=self.source_kind,
                source_ref=str(path),
                event_date=when,
                author_role=author_role(author, owner_handles),
                author_handle=author,
                thread_ref=thread,
                body=text,
                attachments=tuple(m for m in _ATTACH_MARKERS if m in body) or (() if text else (_PLACEHOLDER,)),
                ordinal=seen[key] - 1,
                dated=dated,
            )
