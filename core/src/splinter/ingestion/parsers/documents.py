"""The Owner's own written documents: a folder of plain-text files plus `documents.json`.

The files are Google Docs downloaded as .txt (cover letters, statements of purpose,
articles, CVs, idea docs). A downloaded file carries no reliable date: its mtime is the
download time, which the model forbids as an Event date. So the folder holds an index,
`documents.json`, a JSON list of {"file": "<name>.txt", "title": str, "created" and
"modified": ISO-8601 datetimes with offset}, and the dates come only from there. A file the
index does not date (no entry, one of the two missing, a naive or unparseable time) is one
ParseError; the rest continue.

Each file is split into paragraphs at blank lines and each paragraph is one Record. The text
is the document as it was when last changed, and a .txt holds no per-paragraph history, so
every paragraph is dated `modified` (`RawRecord.dated`): dated `created`, a CV begun in 2023
and edited last month would carry last month's facts as if they were known in 2023. The hash
is still made from `created`, so a later edit of one paragraph leaves the others' ids alone.
Paragraphs with no letter or digit ("---", "* * *") are layout, not writing, and are dropped.

Everything here is the Owner's own text, so every Record is author_role "owner". The handle
is the first of `owner_handles` in sorted order (stable across re-imports with the same
handles, so the hashes repeat), or "owner" when none are given.
"""

from __future__ import annotations

import codecs
import json
import re
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, tzinfo
from pathlib import Path

from ..model import RawRecord, normalise_body
from . import ParseError

INDEX_NAME = "documents.json"
_MAX_BYTES = 10 * 1024 * 1024
_MAX_INDEX_BYTES = 5 * 1024 * 1024
_BLANK_RUN = re.compile(r"\n(?:[^\S\n]*\n)+")  # one or more blank or whitespace-only lines
_HAS_WORD = re.compile(r"[^\W_]")  # a letter or digit in any script


def _load_index(path: Path) -> list:
    raw = (path / INDEX_NAME).read_bytes()
    if len(raw) > _MAX_INDEX_BYTES:
        raise ValueError(f"{INDEX_NAME} is over {_MAX_INDEX_BYTES} bytes")
    entries = json.loads(_decode(raw))
    if not isinstance(entries, list):
        raise ValueError(f"{INDEX_NAME} is not a JSON list")
    return entries


def _decode(raw: bytes) -> str:
    """UTF-8, with or without a BOM; UTF-16 only when it starts with its BOM (some Google
    exports do). A UTF-16 file with no BOM fails as invalid UTF-8 rather than being guessed."""
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16")  # reads the BOM for byte order and strips it
    return raw.decode("utf-8-sig")


def _date(entry: dict, key: str) -> datetime:
    value = entry.get(key)
    if not isinstance(value, str):
        raise ValueError(f"no {key} date")
    when = datetime.fromisoformat(value.strip())
    if when.tzinfo is None or when.utcoffset() is None:
        raise ValueError(f"{key} date has no UTC offset: {value!r}")
    return when


def paragraphs(text: str) -> list[str]:
    """Blank-line separated paragraphs, line endings unified, layout-only ones dropped."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    out = []
    for chunk in _BLANK_RUN.split(text):
        body = normalise_body(chunk)
        if body and _HAS_WORD.search(body):
            out.append(body)
    return out


class DocumentsParser:
    source_kind = "document"

    def detect(self, path: Path) -> bool:
        if not path.is_dir() or not (path / INDEX_NAME).is_file():
            return False
        try:
            entries = _load_index(path)
        except (OSError, ValueError):  # JSONDecodeError and UnicodeDecodeError are ValueErrors
            return False
        return (
            bool(entries)
            and all(isinstance(e, dict) and isinstance(e.get("file"), str) for e in entries)
            and any("created" in e for e in entries)
        )

    def parse(self, path: Path, owner_handles: frozenset[str], tz: tzinfo) -> Iterator[RawRecord | ParseError]:
        # `tz` is unused: index dates carry their own offset, and a naive one is refused
        # rather than guessed.
        try:
            entries = _load_index(path)
        except (OSError, ValueError) as exc:
            yield ParseError(f"{INDEX_NAME}: {type(exc).__name__}: {exc}")
            return
        handle = sorted(owner_handles)[0] if owner_handles else "owner"

        dated: dict[str, dict] = {}
        for i, entry in enumerate(entries):
            name = entry.get("file") if isinstance(entry, dict) else None
            if not isinstance(name, str) or Path(name).name != name or not name:
                yield ParseError(f"{INDEX_NAME} entry {i}: no plain file name")
            elif name in dated:
                yield ParseError(f"{name}: listed twice in {INDEX_NAME}")
            else:
                dated[name] = entry

        on_disk = {p.name for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".txt"}
        for name in sorted(on_disk | dated.keys()):
            if name not in dated:
                yield ParseError(f"{name}: not in {INDEX_NAME}, so it has no date")
                continue
            if name not in on_disk:
                yield ParseError(f"{name}: listed in {INDEX_NAME} but not in the folder")
                continue
            yield from self._parse_file(path / name, dated[name], handle)

    def _parse_file(self, file: Path, entry: dict, handle: str) -> Iterator[RawRecord | ParseError]:
        try:
            when = _date(entry, "created")
            changed = max(when, _date(entry, "modified"))
            if file.stat().st_size > _MAX_BYTES:
                raise ValueError(f"over {_MAX_BYTES} bytes")
            text = _decode(file.read_bytes())
        except (OSError, ValueError) as exc:
            yield ParseError(f"{file.name}: {type(exc).__name__}: {exc}")
            return
        seen: Counter[str] = Counter()
        for body in paragraphs(text):
            seen[body] += 1
            yield RawRecord(
                source_kind=self.source_kind,
                source_ref=str(file),
                event_date=when,
                author_role="owner",
                author_handle=handle,
                thread_ref=file.name,
                body=body,
                ordinal=seen[body] - 1,
                dated=changed if changed > when else None,
            )
