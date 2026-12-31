"""LinkedIn data export (the unzipped Basic or complete archive), via the csv module.

One parser reads three files from the export directory, because ingest() picks one parser
per path and the Owner hands over the whole directory:

- messages.csv: direct messages and InMail, both directions -> "linkedin_message"
- Shares.csv: the Owner's posts -> "linkedin_post"
- Comments.csv: the Owner's comments on posts -> "linkedin_comment"

Each Record carries its own source_kind; the parser's `source_kind` ("linkedin") only names
the import. A file that is missing is skipped; a row that cannot be read yields ParseError
and the rest continue.

Export quirks handled here:
- messages.csv DATE is "YYYY-MM-DD HH:MM:SS UTC". Shares.csv and Comments.csv dates carry no
  zone; LinkedIn writes them in UTC too, so they are read as UTC, not in the Owner's zone.
- CONTENT is HTML (<p>, <br>, lists, links) with entities (&amp;, &nbsp;): block tags become
  line breaks, other tags are dropped, entities unescaped.
- SUBJECT is a conversation's subject, usually repeated on every row of it. It is put on its
  own line above the body only where it first appears or changes (in time order), so the
  same subject is not counted as typed text on every message.
- LinkedIn writes the end of a message about a recommendation: "Write NAME a recommendation:" or
  "Review recommendation:" and a link, the second under "NAME sent you a recommendation". That is
  nobody's words, so it is taken off; a message with nothing else is left out. Only the English
  wording is known.
- FOLDER holds INBOX, ARCHIVE or nothing; none of these marks spam or sponsored mail, so no
  row is dropped on it.
- ShareCommentary wraps each line of a multi-line post in quotes ('text."' / '""' / '"next'),
  an artefact of the export's own quoting. It is removed when every line break carries it.
"""

from __future__ import annotations

import csv
import html
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime, tzinfo
from pathlib import Path

from ..model import RawRecord, author_role, normalise_body
from . import ParseError

_MESSAGES = "messages.csv"
_SHARES = "Shares.csv"
_COMMENTS = "Comments.csv"
_HEADERS = {
    _MESSAGES: {"CONVERSATION ID", "FROM", "DATE", "CONTENT"},
    _SHARES: {"Date", "ShareLink", "ShareCommentary"},
    _COMMENTS: {"Date", "Link", "Message"},
}
_MAX_FIELD = 16 * 1024 * 1024

_BLOCK_END = re.compile(r"<br\s*/?>|</(?:p|div|li|ul|ol|h[1-6]|blockquote)\s*>", re.IGNORECASE)
_LIST_ITEM = re.compile(r"<li(?:\s[^>]*)?>", re.IGNORECASE)
_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_BLANK_RUN = re.compile(r"\n{3,}")
# The block LinkedIn adds itself. The link must be there: a person can type "Ana sent you a recommendation" too.
_APP_BLOCK = re.compile(
    r"(?:^|\n+)(?:[^\n]+ sent you a recommendation\.?\n+)?"
    r"(?:Review recommendation|Write [^\n]+ a recommendation):\s*https?://(?:[\w-]+\.)*linkedin\.com/\S*\s*$",
    re.IGNORECASE,
)


def _html_to_text(text: str) -> str:
    text = _LIST_ITEM.sub("- ", _BLOCK_END.sub("\n", text))
    text = html.unescape(_TAG.sub("", text)).replace(" ", " ")
    return _BLANK_RUN.sub("\n\n", normalise_body(text))


def _unwrap_share_lines(text: str) -> str:
    """'a."\\n""\\n"b' -> 'a.\\n\\nb', only when every line break is wrapped that way."""
    lines = text.split("\n")
    if len(lines) < 2:
        return text
    inner_ok = all(len(line) >= 2 and line[0] == '"' and line[-1] == '"' for line in lines[1:-1])
    if not (lines[0].endswith('"') and lines[-1].startswith('"') and inner_ok):
        return text
    out = [lines[0][:-1]] + [line[1:-1] for line in lines[1:-1]] + [lines[-1][1:]]
    return "\n".join(out)


def _date(value: str) -> datetime:
    """'2024-05-01 10:22:33 UTC' or '2024-05-01 10:22:33' (both UTC) -> aware datetime."""
    value = value.strip()
    if value.endswith(" UTC"):
        value = value[:-4]
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)


def _rows(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    """(line number, row) per CSV row; the BOM, if any, is dropped from the first header."""
    csv.field_size_limit(_MAX_FIELD)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            yield reader.line_num, {k: (v or "") for k, v in row.items() if k is not None}


def _has_header(path: Path, name: str) -> bool:
    try:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            header = next(csv.reader(fh), [])
    except (OSError, UnicodeDecodeError, csv.Error):
        return False
    return _HEADERS[name] <= {h.strip() for h in header}


class LinkedInParser:
    source_kind = "linkedin"

    def detect(self, path: Path) -> bool:
        return path.is_dir() and any(_has_header(path / name, name) for name in _HEADERS)

    def parse(self, path: Path, owner_handles: frozenset[str], tz: tzinfo) -> Iterator[RawRecord | ParseError]:
        # tz is unused: every date in the export is UTC (module docstring).
        owner = sorted(owner_handles)[0] if owner_handles else "owner"
        if (path / _MESSAGES).is_file():
            yield from self._messages(path / _MESSAGES, owner_handles)
        if (path / _SHARES).is_file():
            yield from self._owner_items(path / _SHARES, "linkedin_post", "ShareLink", "ShareCommentary", owner)
        if (path / _COMMENTS).is_file():
            yield from self._owner_items(path / _COMMENTS, "linkedin_comment", "Link", "Message", owner)

    def _messages(self, file: Path, owner_handles: frozenset[str]) -> Iterator[RawRecord | ParseError]:
        parsed: list[tuple[datetime, int, dict[str, str]]] = []
        try:
            for line, row in _rows(file):
                try:
                    parsed.append((_date(row.get("DATE", "")), line, row))
                except ValueError as exc:
                    yield ParseError(f"{file.name} line {line}: {exc}")
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            yield ParseError(f"{file.name}: {type(exc).__name__}: {exc}")
            return
        # Time order within each conversation decides where a subject first appears.
        by_thread: dict[str, list[tuple[datetime, int, dict[str, str]]]] = defaultdict(list)
        for item in parsed:
            by_thread[item[2].get("CONVERSATION ID", "")].append(item)
        seen: Counter[tuple] = Counter()
        for thread, items in sorted(by_thread.items()):
            last_subject = ""
            for when, _line, row in sorted(items, key=lambda i: (i[0], i[1])):
                subject = normalise_body(row.get("SUBJECT", ""))
                body = _APP_BLOCK.sub("", _html_to_text(row.get("CONTENT", "")))
                new_subject = subject and subject != last_subject
                last_subject = subject or last_subject
                if not body:
                    continue
                if new_subject:
                    body = f"{subject}\n{body}"
                author = row.get("FROM", "").strip()
                key = (thread, author, when, body)
                seen[key] += 1
                yield RawRecord(
                    source_kind="linkedin_message",
                    source_ref=str(file),
                    event_date=when,
                    author_role=author_role(author, owner_handles),
                    author_handle=author,
                    thread_ref=thread,
                    body=body,
                    ordinal=seen[key] - 1,
                )

    def _owner_items(
        self, file: Path, kind: str, link_col: str, text_col: str, owner: str
    ) -> Iterator[RawRecord | ParseError]:
        seen: Counter[tuple] = Counter()
        try:
            for line, row in _rows(file):
                try:
                    when = _date(row.get("Date", ""))
                except ValueError as exc:
                    yield ParseError(f"{file.name} line {line}: {exc}")
                    continue
                text = row.get(text_col, "")
                body = normalise_body(_unwrap_share_lines(text) if kind == "linkedin_post" else text)
                if not body:
                    continue
                thread = row.get(link_col, "").strip()
                key = (thread, when, body)
                seen[key] += 1
                yield RawRecord(
                    source_kind=kind,
                    source_ref=str(file),
                    event_date=when,
                    author_role="owner",
                    author_handle=owner,
                    thread_ref=thread,
                    body=body,
                    ordinal=seen[key] - 1,
                )
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            yield ParseError(f"{file.name}: {type(exc).__name__}: {exc}")
