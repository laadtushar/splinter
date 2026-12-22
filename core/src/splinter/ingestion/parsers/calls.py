"""Google Meet call transcript, as Drive exports the "Notes by Gemini" document (.txt or .md).

The file's name carries the start, e.g. "Catch up – 2026_03_11 18_57 GMT – Notes by Gemini.md". Anything before the first
time heading (the title, Gemini's summary) is not a Record, nor is the footer after "Transcription ended after". Between them:

    ### 00:01:23
    **Name Surname:** what was said          (.txt has the same without the marks)

Each spoken line is one Record of kind `call`. It has its own kind because it is speech: it is not the Owner's own writing
(`eval.strata`) and enters no chat style pool (`twin.stylepool`).

**Times are estimates within a block.** Meet writes one time per block of about a minute; a block's lines are spread evenly
up to the next heading (the last block's up to the stated end), so they stay in the order spoken.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime, timedelta, tzinfo
from pathlib import Path

from ..model import RawRecord, author_role
from . import ParseError

_MAX_BYTES = 10 * 1024 * 1024
_START = re.compile(r"(\d{4})_(\d\d)_(\d\d) (\d\d)_(\d\d)")
_CLOCK = r"(\d\d):(\d\d):(\d\d)"
_HEADING = re.compile(rf"(?:#+ )?{_CLOCK}")
_END = re.compile(rf"(?:#+ )?(?:Transcription|Meeting) ended after {_CLOCK}")
_TURN = re.compile(r"(?:\*\*)?([^\W\d_][^:*]{0,60}?):(?:\*\*)?\s+(\S.*)")
_ESCAPE = re.compile(r"\\([^\w\s])")  # Markdown's backslash before punctuation


def _lines(path: Path) -> list[str]:
    if path.suffix.lower() not in (".txt", ".md") or not path.is_file() or path.stat().st_size > _MAX_BYTES:
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines()]


def _clock(m: re.Match) -> timedelta:
    h, mi, s = (int(x) for x in m.groups())
    return timedelta(hours=h, minutes=mi, seconds=s)


class CallTranscriptParser:
    source_kind = "call"

    def detect(self, path: Path) -> bool:
        try:
            return _START.search(path.name) is not None and any(_HEADING.fullmatch(x) for x in _lines(path))
        except OSError:
            return False

    def parse(self, path: Path, owner_handles: frozenset[str], tz: tzinfo) -> Iterator[RawRecord | ParseError]:
        try:
            start = datetime(*(int(x) for x in _START.search(path.name).groups()), tzinfo=tz)
        except (AttributeError, ValueError):
            yield ParseError("a call's file name needs its start, as YYYY_MM_DD HH_MM")
            return
        blocks: list[tuple[timedelta, list[tuple[str, str]]]] = []
        end = None
        for no, line in enumerate(_lines(path), start=1):
            if (m := _END.fullmatch(line)) is not None:
                end = _clock(m)
                break
            if (m := _HEADING.fullmatch(line)) is not None:
                blocks.append((_clock(m), []))
            elif blocks and line:
                if (m := _TURN.fullmatch(line)) is None:
                    yield ParseError(f"line {no}: no speaker")  # the line's text is not repeated
                    continue
                blocks[-1][1].append((m.group(1), _ESCAPE.sub(r"\1", m.group(2)) if path.suffix.lower() == ".md" else m.group(2)))
        for i, (at, turns) in enumerate(blocks):
            until = blocks[i + 1][0] if i + 1 < len(blocks) else end
            span = until - at if until is not None and until > at else timedelta(seconds=len(turns))
            for n, (speaker, text) in enumerate(turns):
                yield RawRecord(
                    source_kind=self.source_kind,
                    source_ref=str(path),
                    event_date=start + at + span * n / len(turns),
                    author_role=author_role(speaker, owner_handles),
                    author_handle=speaker,
                    thread_ref=path.stem,
                    body=text,
                    ordinal=0,
                )
