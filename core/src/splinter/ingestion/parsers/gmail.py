"""Gmail export from Google Takeout (an .mbox file), via the stdlib `mailbox` and `email`.

Only the Owner's own sent mail becomes Records, and only the Owner's own words: the consent
covers nothing else. Per message:

Kept: `From` is one of the Owner's addresses (the `owner_handles`), at least one recipient is
neither the Owner nor automated, and none matches the exclusion list.
Skipped: bulk or automated mail (List-Unsubscribe, Auto-Submitted other than "no", Precedence
bulk/list/junk, X-Autoreply, noreply senders, recipients that are all automated), anything
with a text/calendar part, drafts, spam and trash (X-Gmail-Labels), mail to oneself only, and
messages with no text left after cleaning. A message with any recipient on the exclusion list
(employer, clients) is skipped whole, even if other recipients are fine.

The exclusion list is required: a parser built without one yields one ParseError and nothing
else, so a forgotten list cannot import excluded mail. `load_exclusions(path)` reads a file:
one entry per line; an entry with "@" in the middle is an address, any other is a domain
(subdomains match too; "@domain" works as well); "#" starts a comment.

Text: text/plain, else the HTML part converted with html.parser (blockquote, gmail_quote and
gmail_signature elements dropped). An attachment, a part with a file name and everything inside an attached
message are never read: they are usually somebody else's words. Then removed: ">" quoted lines, "On ... wrote:" and its
Gmail-localised forms (en, de, fr, es, it, pt, nl, sv) with what they introduce, forwarded
and "Original Message" blocks, a "-- " signature, sign-off blocks after a closing phrase
("Thanks," then the name and contact lines), "Sent from my ..." lines and legal footers. Last, the line breaks
a mail program put into a long line are taken out again (`_join_wrapped`). A message `ingestion.gmail_sent` wrote
(`OWN_WORDS` header) is clean already and is taken as it is.

Only the headers of a message are read until it is known to be wanted, so a mailbox of many GB, most of it
attachments and other people's mail, is read quickly and never held in memory.

Dates come from the Date header (never the import time); a message without a usable one is a
ParseError. Thread: X-GM-THRID, else the root of References/In-Reply-To, else the message's
own id; message ids are hashed because they contain addresses. Recipients are put on the
Record as raw `counterparts` for Privacy to pseudonymise; the Record's own text keeps no
header.

Known limits: see docs/research/paper-method.md (Gmail) and the tests; quote styles other than
the above (e.g. a bare "Quote:" intro, or an Outlook block in another language) are not
stripped.
"""

from __future__ import annotations

import contextlib
import email
import hashlib
import mailbox
import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, tzinfo
from email import policy
from email.message import Message
from email.parser import BytesHeaderParser
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path

from ..model import RawRecord, normalise_body
from . import ParseError

_NOREPLY = re.compile(r"(?:^|[._+-])(?:no[-_.]?reply|do[-_.]?not[-_.]?reply|mailer-daemon|postmaster|bounces?)(?:[._+-]|@)", re.I)
_BULK_PRECEDENCE = {"bulk", "list", "junk"}
_SKIP_LABELS = {"drafts", "draft", "spam", "trash"}
OWN_WORDS = "X-Splinter-Own-Words"

# --- exclusions --------------------------------------------------------------------------


def load_exclusions(path: Path) -> frozenset[str]:
    """Entries, lower-cased: full addresses (contain "@" after position 0) or bare domains."""
    out = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        entry = line.split("#", 1)[0].strip().lower()
        if entry:
            out.add(entry.removeprefix("@") if entry.startswith("@") else entry)
    return frozenset(out)


def _excluded(address: str, entries: frozenset[str]) -> bool:
    if address in entries:
        return True
    domain = address.rpartition("@")[2]
    return any("@" not in e and (domain == e or domain.endswith("." + e)) for e in entries)


# --- text extraction ---------------------------------------------------------------------

_BLOCK = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "table", "pre"}
_PARAGRAPH = {"p", "ul", "ol", "table", "pre", "h1", "h2", "h3", "h4", "h5", "h6"}
_VOID = {"br", "img", "hr", "meta", "link", "input", "wbr"}
_DROP_TAGS = {"script", "style", "head", "title"}


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip: tuple[str, int] | None = None  # (tag, nesting depth) of the dropped element
        self._fresh = True  # nothing visible yet on the current line
        self._pre = 0

    def _new_line(self) -> None:
        self.out.append("\n")
        self._fresh = True

    def _block(self) -> None:
        """A block starts and ends on a line of its own: one break, however deeply blocks are nested."""
        if not self._fresh:
            self._new_line()

    def handle_starttag(self, tag, attrs):
        if self._skip:
            if tag == self._skip[0]:
                self._skip = (tag, self._skip[1] + 1)
            return
        classes = (dict(attrs).get("class") or "").split()
        if tag in _DROP_TAGS or tag == "blockquote" or "gmail_quote" in classes or "gmail_signature" in classes \
                or "gmail_attr" in classes:
            if tag not in _VOID:
                self._skip = (tag, 1)
            return
        if tag == "br":
            self._new_line()
            return
        if tag in _BLOCK:
            self._block()
        if tag in _PARAGRAPH and self.out:
            self._new_line()
        if tag == "li":
            self.out.append("- ")
        self._pre += tag == "pre"

    def handle_endtag(self, tag):
        if self._skip:
            if tag == self._skip[0]:
                depth = self._skip[1] - 1
                self._skip = (tag, depth) if depth else None
            return
        if tag in ("td", "th"):
            self.out.append(" ")
        elif tag in _BLOCK:
            self._block()
        self._pre -= tag == "pre" and self._pre > 0

    def handle_data(self, data):
        if self._skip:
            return
        if not self._pre:  # a line break in the HTML source is a space
            data = re.sub(r"[ \t\r\n]+", " ", data)
            data = data.lstrip(" ") if self._fresh else data
        if data:
            self.out.append(data)
            self._fresh = self._pre > 0 and data.endswith("\n")


def _html_to_text(html: str) -> str:
    parser = _Text()
    parser.feed(html)
    parser.close()
    return "".join(parser.out).replace("\xa0", " ")


_VERBS = r"wrote|schrieb|a écrit|escribió|ha scritto|escreveu|schreef|skrev"
# "On Mon, 1 Jan 2024 at 10:00, A <a@x> wrote:", "Am ... schrieb A:", "Le ... a écrit :",
# "El ... escribió:", "Il giorno ... ha scritto:", "Em ... escreveu:", "Op ... schreef A:",
# "Den ... skrev A:". The line may be wrapped over up to four lines.
_ATTRIBUTION = re.compile(
    rf"^(?:On|Am|Le|El|Il giorno|Em|Op|Den)\s.{{3,400}}?\b(?:{_VERBS})\b[^:\n]{{0,160}}?\s?:\s*$",
    re.IGNORECASE | re.DOTALL,
)
_CUT_MARKERS = re.compile(
    r"^\s*(?:-{2,}\s*(?:Forwarded message|Original Message|Message transféré|Weitergeleitete Nachricht|"
    r"Mensaje reenviado|Messaggio inoltrato|Mensagem encaminhada|Doorgestuurd bericht|Videresend(?:t|ing)?|"
    r"Ursprüngliche Nachricht|Message d'origine|Mensaje original|Messaggio originale|Mensagem original)"
    r"[^\n]*-{0,}|Begin forwarded message:|_{10,}\s*)\s*$",
    re.IGNORECASE,
)
_OUTLOOK_HEAD = re.compile(r"^\s*(?:From|Von|De|Da|Van|Från):\s.+$", re.IGNORECASE)
_OUTLOOK_NEXT = re.compile(r"^\s*(?:Sent|Date|Gesendet|Envoyé|Enviado|Inviato|Verzonden|Skickat|Datum):\s", re.IGNORECASE)
_SENT_FROM = re.compile(r"^\s*(?:Sent from my \w[\w ]*|Sent from (?:Mail|Outlook) for \w+|Get Outlook for \w+|Sent via .*|Envoyé de mon .*|Von meinem .* gesendet|Enviado desde mi .*)\s*$", re.IGNORECASE)
_CLOSING = re.compile(
    r"^\s*(?:thanks(?: a lot| so much| again)?|thank you|many thanks|cheers|best(?: wishes| regards)?|kind regards|"
    r"warm regards|regards|yours(?: sincerely| faithfully)?|sincerely|love|take care|talk soon|"
    r"cordialement|bien cordialement|mit freundlichen grüßen|viele grüße|liebe grüße|saludos|un saludo|"
    r"cordiali saluti|grazie|abraços|atenciosamente|met vriendelijke groet|vänliga hälsningar|"
    r"thx|ta|bye)\s*[,.!]?\s*$",
    re.IGNORECASE,
)
_FOOTER = re.compile(
    r"confidential|intended (?:solely )?(?:for|recipient)|privileged|disclaimer|if you have received this (?:e-?mail|message)|"
    r"please consider the environment|unauthori[sz]ed (?:use|disclosure)|virus|registered in england|"
    r"this (?:e-?mail|message) (?:and any|is)|vertraulich|confidentiel|confidencial|riservat",
    re.IGNORECASE,
)


def _strip_quotes(lines: list[str]) -> list[str]:
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.lstrip().startswith(">"):
            i += 1
            continue
        if _CUT_MARKERS.match(line):
            break  # forwarded or original-message block: everything after is someone else's
        if _SENT_FROM.match(line):
            i += 1
            continue
        if _OUTLOOK_HEAD.match(line) and any(_OUTLOOK_NEXT.match(x) for x in lines[i + 1:i + 5]):
            break
        attribution = next((k for k in range(1, 5) if i + k <= n and
                            _ATTRIBUTION.match(" ".join(x.strip() for x in lines[i:i + k]))), 0)
        if attribution:
            j = i + attribution
            while j < n and not lines[j].strip():
                j += 1
            if j < n and lines[j].lstrip().startswith(">"):
                i = j  # inline-reply style: only ">" lines are theirs
                continue
            break  # unprefixed quote (converted HTML): everything after is theirs
        out.append(line)
        i += 1
    return out


def _unescape_from(lines: list[str]) -> list[str]:
    """mbox writes a line that starts with "From " as ">From ", which looks like a quoted one. It is put back only where the message
    quotes nobody: no other line starts with ">", and none before it ends with the colon of "Sam wrote:"."""
    if any(x.startswith(">") and not x.startswith(">From ") for x in lines):
        return lines
    out: list[str] = []
    for x in lines:
        above = next((y for y in reversed(out) if y.strip()), "")
        out.append(x[1:] if x.startswith(">From ") and not above.rstrip().endswith(":") else x)
    return out


def _strip_signature(lines: list[str]) -> list[str]:
    for k in range(len(lines) - 1, max(-1, len(lines) - 16), -1):
        if lines[k].rstrip() in ("-- ", "--", "—", "-- \u200b"):
            return lines[:k]
    tail_start = max(0, len(lines) - 9)
    for k in range(len(lines) - 1, tail_start - 1, -1):
        if _CLOSING.match(lines[k]):
            rest = [x for x in lines[k + 1:] if x.strip()]
            if len(rest) <= 7 and all(len(x) <= 100 for x in rest):
                return lines[:k + 1]
            break
    return lines


def _strip_footer(text: str) -> str:
    paragraphs = re.split(r"\n\s*\n", text)
    while paragraphs and _FOOTER.search(paragraphs[-1]) and len(paragraphs) > 1:
        paragraphs.pop()
    if len(paragraphs) == 1 and _FOOTER.search(paragraphs[0]) and len(paragraphs[0]) > 200:
        return ""
    return "\n\n".join(paragraphs)


def clean_text(raw: str) -> str:
    """The Owner's own words from a message body (see the module docstring)."""
    text = normalise_body(raw)
    lines = _strip_signature(_strip_quotes(_unescape_from(text.split("\n"))))
    text = _strip_footer("\n".join(lines))
    return re.sub(r"\n{3,}", "\n\n", normalise_body(text))


_WIDTH = 78  # Gmail breaks plain text so that no line is longer (RFC 5322's recommended limit)


def _join_wrapped(text: str, html: str | None) -> str:
    """`text` without the line breaks the mail program put in. When the message also has an HTML version (`html`, as
    text), a break goes only if the words around it stand on one line there. Without one, it goes only if the next
    word would not have fitted into `_WIDTH` characters, which is where a program breaks a line and rarely where a person does."""
    words = lambda line: line.replace("*", "").split()  # noqa: E731 - the plain version writes bold as *bold*
    there = None if html is None else [" ".join(words(line)) for line in html.split("\n")]

    def wrapped(a: str, b: str) -> bool:
        if not a.strip() or not b.strip():
            return False
        if there is not None:
            seam = " ".join(words(a)[-3:] + words(b)[:3])
            return any(seam in line for line in there)
        return len(a) <= _WIDTH < len(a) + 1 + len(b.split()[0]) and not re.match(r"\s*(?:[-*•]|\d+[.)])\s", b)

    lines = text.split("\n")
    out = lines[:1]
    for a, b in zip(lines, lines[1:]):
        if wrapped(a, b):
            out[-1] = f"{out[-1]} {b.lstrip()}"
        else:
            out.append(b)
    return "\n".join(out)


# --- message parsing ---------------------------------------------------------------------


def _own_parts(msg: Message) -> Iterator[Message]:
    """The parts that are the message itself: no attachment, no named file, nothing of an attached message."""
    if msg.get_content_disposition() == "attachment" or msg.get_filename() or msg.get_content_maintype() == "message":
        return
    if msg.is_multipart():
        for part in msg.get_payload():
            yield from _own_parts(part)
    else:
        yield msg


def own_words(msg: Message) -> str | None:
    """The sender's own words in a message, "" when there are none; None when it has a calendar part."""
    if any(p.get_content_type() in ("text/calendar", "application/ics") for p in msg.walk()):
        return None
    parts = list(_own_parts(msg))
    plain, html = ("\n".join(_decode(p) for p in parts if p.get_content_type() == kind) for kind in ("text/plain", "text/html"))
    if msg.get(OWN_WORDS):
        return normalise_body(plain)
    shown = _html_to_text(html) if html else None
    if plain.strip():
        return _join_wrapped(clean_text(plain), shown)
    return clean_text(shown or "")


def _decode(part: Message) -> str:
    payload = part.get_payload(decode=True)
    if payload is None:
        return ""
    for charset in (part.get_content_charset(), "utf-8"):
        try:
            return payload.decode(charset or "utf-8")
        except (LookupError, UnicodeDecodeError):
            continue
    return payload.decode("utf-8", "replace")


def addresses(msg: Message, *names: str) -> list[tuple[str, str]]:
    """(display name, lower-case address) for the named headers."""
    values = [str(v) for n in names for v in msg.get_all(n, [])]
    return [(name.strip(), addr.strip().lower()) for name, addr in getaddresses(values) if "@" in addr]


def _automated(msg: Message, sender: str) -> bool:
    if msg.get("List-Unsubscribe") or msg.get("X-Autoreply") or msg.get("X-Autorespond"):
        return True
    auto = str(msg.get("Auto-Submitted", "no")).strip().lower()
    if auto and auto != "no":
        return True
    if str(msg.get("Precedence", "")).strip().lower() in _BULK_PRECEDENCE:
        return True
    return bool(_NOREPLY.search(sender))


def _hash_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _thread(msg: Message, when: datetime, subject: str) -> str:
    if thrid := str(msg.get("X-GM-THRID", "")).strip():
        return f"gmail:t:{thrid}"
    refs = re.findall(r"<[^<>\s]+>", str(msg.get("References", "")))
    root = (refs[0] if refs else None) or next(iter(re.findall(r"<[^<>\s]+>", str(msg.get("In-Reply-To", "")))), None) \
        or next(iter(re.findall(r"<[^<>\s]+>", str(msg.get("Message-ID", "")))), None)
    return f"gmail:r:{_hash_id(root)}" if root else f"gmail:s:{_hash_id(subject + when.isoformat())}"


def sent_at(msg: Message) -> datetime:
    value = msg.get("Date")
    if not value:
        raise ValueError("no Date header")
    when = parsedate_to_datetime(str(value))
    return when.replace(tzinfo=UTC) if when.tzinfo is None else when


def _display_aliases(name: str) -> list[str]:
    parts = [p for p in re.split(r"\s+", name.strip(" \"'")) if p]
    if not parts or "@" in name:
        return []
    return [" ".join(parts)] + ([parts[0]] if len(parts) > 1 and len(parts[0]) >= 3 else [])


def wanted(head: Message, owners: frozenset[str], never: frozenset[str]) -> list[tuple[str, str]] | None:
    """The people the Owner wrote this message to, as (display name, address), or None when it is not imported: not sent by
    the Owner, a draft, spam or deleted, automated, only to the Owner or to machines, or to anyone in `never`."""
    senders = addresses(head, "From")
    if not senders or senders[0][1] not in owners:
        return None
    if gmail_labels(head) & _SKIP_LABELS or _automated(head, senders[0][1]):
        return None
    recipients = addresses(head, "To", "Cc", "Bcc", "Delivered-To", "Resent-To")
    if any(_excluded(a, never) for _, a in recipients):
        return None
    return [(n, a) for n, a in recipients if a not in owners and not _NOREPLY.search(a)] or None


def gmail_labels(head: Message) -> set[str]:
    return {x.strip().lower() for x in str(head.get("X-Gmail-Labels", "")).split(",")}


class Mailbox:
    """An mbox whose messages are read one at a time, headers first."""

    def __init__(self, path: Path) -> None:
        self._box = mailbox.mbox(str(path), create=False)
        self.keys = list(self._box.keys())

    def head_bytes(self, key: int) -> bytes:
        out = []
        with contextlib.closing(self._box.get_file(key)) as fh:
            while (line := fh.readline()).strip():
                out.append(line)
        return b"".join(out).replace(b"\r\n", b"\n")

    def head(self, key: int) -> Message:
        return BytesHeaderParser(policy=policy.default).parsebytes(self.head_bytes(key) + b"\n")

    def message(self, key: int) -> Message:
        return email.message_from_bytes(self._box.get_bytes(key), policy=policy.default)

    def __enter__(self) -> Mailbox:
        return self

    def __exit__(self, *_) -> None:
        self._box.close()


class GmailMboxParser:
    source_kind = "gmail"

    def __init__(self, exclusions: frozenset[str] | None = None) -> None:
        self.exclusions = exclusions
        self.left_out = 0  # messages of the last `parse` that only the exclusion list keeps out

    def detect(self, path: Path) -> bool:
        if not path.is_file():
            return False
        if path.suffix.lower() == ".mbox":
            return True
        try:
            with path.open("rb") as fh:
                return fh.read(5) == b"From "
        except OSError:
            return False

    def parse(self, path: Path, owner_handles: frozenset[str], tz: tzinfo) -> Iterator[RawRecord | ParseError]:
        if self.exclusions is None:
            yield ParseError("gmail: no exclusion list given; pass GmailMboxParser(exclusions=frozenset()) to import without one")
            return
        owners = frozenset(h.strip().lower() for h in owner_handles)
        seen: Counter[tuple] = Counter()
        self.left_out = 0
        try:
            box = Mailbox(path)
        except (OSError, mailbox.Error) as exc:
            yield ParseError(f"{path.name}: {type(exc).__name__}: {exc}")
            return
        with box:
            for key in box.keys:
                try:
                    head = box.head(key)
                    people = wanted(head, owners, self.exclusions)
                    self.left_out += people is None and wanted(head, owners, frozenset()) is not None
                    record = None if people is None else self._record(box.message(key), people, key, path, seen)
                except Exception as exc:  # one malformed message must not stop the export
                    yield ParseError(f"{path.name} message {key}: {type(exc).__name__}: {exc}")
                    continue
                if record is not None:
                    yield record

    def _record(self, msg: Message, people: list[tuple[str, str]], key: int, path: Path, seen: Counter) -> RawRecord | None:
        text = own_words(msg)
        if not text:
            return None
        when = sent_at(msg)  # ValueError -> ParseError for this message only
        subject = str(msg.get("Subject", ""))
        thread = _thread(msg, when, subject)
        counterparts = tuple(dict.fromkeys(a for _, a in people))
        k = (thread, when, text)
        seen[k] += 1
        return RawRecord(
            source_kind="gmail_message",
            source_ref=f"{path.name}#{key}",
            event_date=when,
            author_role="owner",
            author_handle="owner",
            thread_ref=thread,
            body=text,
            ordinal=seen[k] - 1,
            counterparts=counterparts,
        )


def recipient_contacts(path: Path, owner_handles: frozenset[str]) -> dict[str, tuple[str, ...]]:
    """address -> display-name aliases for every recipient in the mbox, so Privacy can hide a
    recipient's name when the Owner writes it in the text. Raw: used in memory only."""
    owners = frozenset(h.strip().lower() for h in owner_handles)
    found: dict[str, tuple[str, ...]] = {}
    with Mailbox(path) as box:
        for key in box.keys:
            try:
                head = box.head(key)
                sender = addresses(head, "From")
                if not sender or sender[0][1] not in owners:
                    continue
                for name, addr in addresses(head, "To", "Cc", "Bcc"):
                    if addr not in owners:
                        found[addr] = aliases(name, found.get(addr, ()))
            except Exception:
                continue
    return found


def aliases(name: str, known: tuple[str, ...] = ()) -> tuple[str, ...]:
    """`known` with what a display name adds to it: the full name and the first name."""
    return tuple(dict.fromkeys([*known, *_display_aliases(name)]))
