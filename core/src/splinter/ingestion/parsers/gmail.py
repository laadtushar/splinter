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
gmail_signature elements dropped). Then removed: ">" quoted lines, "On ... wrote:" and its
Gmail-localised forms (en, de, fr, es, it, pt, nl, sv) with what they introduce, forwarded
and "Original Message" blocks, a "-- " signature, sign-off blocks after a closing phrase
("Thanks," then the name and contact lines), "Sent from my ..." lines and legal footers.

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

import hashlib
import mailbox
import re
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, tzinfo
from email import policy
from email.message import Message
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path

from ..model import RawRecord, normalise_body
from . import ParseError

_NOREPLY = re.compile(r"(?:^|[._+-])(?:no[-_.]?reply|do[-_.]?not[-_.]?reply|mailer-daemon|postmaster|bounces?)(?:[._+-]|@)", re.I)
_BULK_PRECEDENCE = {"bulk", "list", "junk"}
_SKIP_LABELS = {"drafts", "draft", "spam", "trash"}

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

_BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "table", "pre"}
_PARAGRAPH = {"p", "ul", "ol", "table", "pre", "h1", "h2", "h3", "h4", "h5", "h6"}
_VOID = {"br", "img", "hr", "meta", "link", "input", "wbr"}
_DROP_TAGS = {"script", "style", "head", "title"}


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip: tuple[str, int] | None = None  # (tag, nesting depth) of the dropped element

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
        if tag == "li":
            self.out.append("- ")
        elif tag in _PARAGRAPH:
            self.out.append("\n")

    def handle_startendtag(self, tag, attrs):
        if not self._skip and tag in _BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if self._skip:
            if tag == self._skip[0]:
                depth = self._skip[1] - 1
                self._skip = (tag, depth) if depth else None
            return
        if tag in _BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.out.append(data)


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
    lines = _strip_signature(_strip_quotes(text.split("\n")))
    text = _strip_footer("\n".join(lines))
    return re.sub(r"\n{3,}", "\n\n", normalise_body(text))


# --- message parsing ---------------------------------------------------------------------


def _body(msg: Message) -> str | None:
    """text/plain else HTML, ignoring attachments; None when a calendar part is present."""
    plain: list[str] = []
    html: list[str] = []
    for part in msg.walk():
        ctype = part.get_content_type()
        if ctype in ("text/calendar", "application/ics"):
            return None
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        if ctype in ("text/plain", "text/html"):
            (plain if ctype == "text/plain" else html).append(_decode(part))
    if plain and any(p.strip() for p in plain):
        return "\n".join(plain)
    return _html_to_text("\n".join(html)) if html else ""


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


def _addresses(msg: Message, *names: str) -> list[tuple[str, str]]:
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


def _date(msg: Message) -> datetime:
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


class GmailMboxParser:
    source_kind = "gmail"

    def __init__(self, exclusions: frozenset[str] | None = None) -> None:
        self.exclusions = exclusions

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
        try:
            box = mailbox.mbox(str(path), factory=lambda fh: _read(fh), create=False)
            keys = list(box.keys())
        except (OSError, mailbox.Error) as exc:
            yield ParseError(f"{path.name}: {type(exc).__name__}: {exc}")
            return
        for key in keys:
            try:
                msg = box[key]
                record = self._record(msg, key, path, owners, seen)
            except Exception as exc:  # one malformed message must not stop the export
                yield ParseError(f"{path.name} message {key}: {type(exc).__name__}: {exc}")
                continue
            if record is not None:
                yield record
        box.close()

    def _record(self, msg: Message, key: int, path: Path, owners: frozenset[str], seen: Counter) -> RawRecord | None:
        senders = _addresses(msg, "From")
        if not senders or senders[0][1] not in owners:
            return None
        labels = {x.strip().lower() for x in str(msg.get("X-Gmail-Labels", "")).split(",")}
        if labels & _SKIP_LABELS or _automated(msg, senders[0][1]):
            return None
        recipients = _addresses(msg, "To", "Cc", "Bcc", "Delivered-To", "Resent-To")
        assert self.exclusions is not None
        if any(_excluded(a, self.exclusions) for _, a in recipients):
            return None
        people = [(n, a) for n, a in recipients if a not in owners and not _NOREPLY.search(a)]
        if not people:
            return None
        body = _body(msg)
        if body is None:
            return None
        text = clean_text(body)
        if not text:
            return None
        when = _date(msg)  # ValueError -> ParseError for this message only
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
    found: dict[str, list[str]] = {}
    box = mailbox.mbox(str(path), factory=lambda fh: _read(fh), create=False)
    for key in list(box.keys()):
        try:
            msg = box[key]
            sender = _addresses(msg, "From")
            if not sender or sender[0][1] not in owners:
                continue
            for name, addr in _addresses(msg, "To", "Cc", "Bcc"):
                if addr not in owners:
                    found.setdefault(addr, [])
                    found[addr].extend(a for a in _display_aliases(name) if a not in found[addr])
        except Exception:
            continue
    box.close()
    return {a: tuple(v) for a, v in found.items()}


def _read(fh) -> Message:
    import email

    return email.message_from_binary_file(fh, policy=policy.default)
