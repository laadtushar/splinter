"""Gmail mbox parser tests. Synthetic data only: invented names, example.com addresses."""

from __future__ import annotations

import mailbox
from email.message import EmailMessage
from email.utils import format_datetime
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from splinter.ingestion import RawRecord, ingest
from splinter.ingestion.parsers import ParseError
from splinter.ingestion.parsers.gmail import GmailMboxParser, load_exclusions

LONDON = ZoneInfo("Europe/London")
OWNER = "owner.test@example.com"
OWNER2 = "owner.alt@example.com"
FRIEND = "Sam Example <sam@example.com>"


def _msg(*, frm=OWNER, to=FRIEND, body="Hello Sam, lunch on Tuesday?", subject="Lunch", when=None,
         headers=None, html=None, mid=None) -> EmailMessage:
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = frm, to, subject
    m["Date"] = format_datetime(when or datetime(2024, 5, 1, 10, 0, tzinfo=UTC))
    m["Message-ID"] = mid or f"<{abs(hash((frm, to, subject, body)))}@example.com>"
    for k, v in (headers or {}).items():
        m[k] = v
    if html is not None:
        m.set_content(html, subtype="html")
    else:
        m.set_content(body)
    return m


def _mbox(tmp_path: Path, *msgs: EmailMessage, name="mail.mbox") -> Path:
    path = tmp_path / name
    box = mailbox.mbox(str(path))
    for m in msgs:
        box.add(m)
    box.flush()
    box.close()
    return path


def _parse(path: Path, exclude=frozenset(), owners=(OWNER, OWNER2)) -> list[RawRecord | ParseError]:
    return list(GmailMboxParser(exclusions=exclude).parse(path, frozenset(owners), LONDON))


def _records(path: Path, **kw) -> list[RawRecord]:
    out = _parse(path, **kw)
    assert not [o for o in out if isinstance(o, ParseError)], out
    return out  # type: ignore[return-value]


# --- which messages are kept -------------------------------------------------------------

def test_sent_message_becomes_an_owner_record(tmp_path):
    (r,) = _records(_mbox(tmp_path, _msg()))
    assert r.source_kind == "gmail_message"
    assert r.author_role == "owner"
    assert r.body == "Hello Sam, lunch on Tuesday?"
    assert r.event_date == datetime(2024, 5, 1, 10, 0, tzinfo=UTC)


def test_received_mail_is_skipped(tmp_path):
    path = _mbox(tmp_path, _msg(frm=FRIEND, to=OWNER, body="Yes, Tuesday."))
    assert _records(path) == []


def test_second_owner_address_counts_and_case_is_ignored(tmp_path):
    path = _mbox(tmp_path, _msg(frm=f"Owner Test <{OWNER2.upper()}>"))
    assert len(_records(path)) == 1


def test_bulk_and_automated_mail_is_skipped(tmp_path):
    msgs = [
        _msg(body="a", headers={"List-Unsubscribe": "<mailto:u@example.com>"}),
        _msg(body="b", headers={"Auto-Submitted": "auto-replied"}),
        _msg(body="c", headers={"Precedence": "bulk"}),
        _msg(body="d", headers={"Precedence": "list"}),
        _msg(body="e", frm="noreply@example.com"),
        _msg(body="f", to="No Reply <no-reply@example.com>"),
        _msg(body="g", to="do-not-reply@example.com"),
    ]
    assert _records(_mbox(tmp_path, *msgs)) == []


def test_auto_submitted_no_is_not_automated(tmp_path):
    assert len(_records(_mbox(tmp_path, _msg(headers={"Auto-Submitted": "no"})))) == 1


def test_noreply_cc_does_not_hide_a_human_recipient(tmp_path):
    path = _mbox(tmp_path, _msg(to=FRIEND, headers={"Cc": "noreply@example.com"}))
    assert len(_records(path)) == 1


def test_mail_to_self_only_is_skipped(tmp_path):
    assert _records(_mbox(tmp_path, _msg(to=OWNER2))) == []


def test_drafts_spam_and_trash_are_skipped(tmp_path):
    msgs = [_msg(body=f"x{i}", headers={"X-Gmail-Labels": lab}) for i, lab in enumerate(
        ["Drafts", "Spam,Sent", "Trash", "Sent,Inbox"])]
    assert [r.body for r in _records(_mbox(tmp_path, *msgs))] == ["x3"]


def test_excluded_domain_and_address_are_skipped(tmp_path):
    exc = tmp_path / "exclude.txt"
    exc.write_text("# employer and clients\nemployer.example.org\n@client.example.net\nprivate@example.com\n")
    msgs = [
        _msg(body="1", to="Boss <boss@employer.example.org>"),
        _msg(body="2", to="x@mail.employer.example.org"),
        _msg(body="3", to=f"{FRIEND}, c@client.example.net"),  # one excluded recipient hides the message
        _msg(body="4", to="Private@Example.com"),
        _msg(body="5", to="ok@example.com", headers={"Cc": "a@employer.example.org"}),
        _msg(body="6", to="employer.example.org.fake@example.com"),  # not a suffix match
    ]
    out = _records(_mbox(tmp_path, *msgs), exclude=load_exclusions(exc))
    assert [r.body for r in out] == ["6"]


def test_parser_without_an_exclusion_list_refuses_to_parse(tmp_path):
    out = list(GmailMboxParser().parse(_mbox(tmp_path, _msg()), frozenset({OWNER}), LONDON))
    assert len(out) == 1 and isinstance(out[0], ParseError)


def test_calendar_invites_and_empty_messages_are_skipped(tmp_path):
    invite = _msg(body="Join us")
    invite.add_attachment("BEGIN:VCALENDAR\nEND:VCALENDAR\n", subtype="calendar", filename="invite.ics")
    only_attachment = EmailMessage()
    only_attachment["From"], only_attachment["To"], only_attachment["Date"] = OWNER, FRIEND, format_datetime(datetime(2024, 5, 1, tzinfo=UTC))
    only_attachment.set_content("")
    only_attachment.add_attachment(b"%PDF", maintype="application", subtype="pdf", filename="a.pdf")
    assert _records(_mbox(tmp_path, invite, only_attachment)) == []


def test_missing_date_is_a_parse_error_not_the_current_time(tmp_path):
    m = _msg()
    del m["Date"]
    out = _parse(_mbox(tmp_path, m, _msg(body="fine")))
    assert [type(o) for o in out] == [ParseError, RawRecord]


def test_ingest_detects_mbox_and_reports(tmp_path):
    path = _mbox(tmp_path, _msg(), _msg(frm=FRIEND, to=OWNER, body="hi"))
    got: list[RawRecord] = []
    rep = ingest(path, owner_handles={OWNER}, tz=LONDON, seen_hashes=set(), write=got.append,
                 parsers=[GmailMboxParser(exclusions=frozenset())])
    assert (rep.source_kind, rep.parsed, rep.failed) == ("gmail", 1, 0)


# --- text extraction ---------------------------------------------------------------------

def _body_of(tmp_path: Path, body: str | None = None, **kw) -> str:
    (r,) = _records(_mbox(tmp_path, _msg(body=body, **kw)))
    return r.body


def test_quoted_reply_in_english_is_stripped(tmp_path):
    body = ("Sounds good, see you then.\n\n"
            "On Mon, 29 Apr 2024 at 09:00, Sam Example <sam@example.com> wrote:\n"
            "> Are you free Tuesday?\n> Let me know.\n")
    assert _body_of(tmp_path, body) == "Sounds good, see you then."


def test_wrapped_attribution_and_inline_replies(tmp_path):
    body = ("On Mon, 29 Apr 2024 at 09:00, Sam Example\n<sam@example.com> wrote:\n\n"
            "> Are you free Tuesday?\n\nYes, Tuesday works.\n\n> And Friday?\n\nFriday too.")
    assert _body_of(tmp_path, body) == "Yes, Tuesday works.\n\nFriday too."


def test_unprefixed_quote_after_attribution_is_cut(tmp_path):
    body = "Thanks!\n\nOn 29/04/2024 09:00, Sam Example wrote:\nAre you free Tuesday?\nAlso bring snacks."
    assert _body_of(tmp_path, body) == "Thanks!"


def test_localised_attributions_are_stripped(tmp_path):
    heads = [
        "Am 29.04.2024 um 09:00 schrieb Sam Beispiel <sam@example.com>:",
        "Le 29 avr. 2024 à 09:00, Sam Exemple <sam@example.com> a écrit :",
        "El 29 abr 2024, a las 9:00, Sam Ejemplo <sam@example.com> escribió:",
        "Il giorno lun 29 apr 2024 alle ore 09:00 Sam Esempio <sam@example.com> ha scritto:",
        "Em seg., 29 de abr. de 2024 às 09:00, Sam Exemplo <sam@example.com> escreveu:",
        "Op ma 29 apr. 2024 om 09:00 schreef Sam Voorbeeld <sam@example.com>:",
        "Den mån 29 apr. 2024 kl. 09:00 skrev Sam Exempel <sam@example.com>:",
    ]
    for n, head in enumerate(heads):
        d = tmp_path / str(n)
        d.mkdir()
        assert _body_of(d, f"Mein Text.\n\n{head}\n> zitiert\n") == "Mein Text.", head


def test_forwarded_block_is_cut(tmp_path):
    body = ("FYI, see below.\n\n---------- Forwarded message ---------\nFrom: Pat Example <pat@example.com>\n"
            "Date: Mon, 29 Apr 2024\nSubject: Hi\n\nPat's words.")
    assert _body_of(tmp_path, body) == "FYI, see below."


def test_outlook_header_block_and_original_message_are_cut(tmp_path):
    body = ("Agreed.\n\nFrom: Pat Example <pat@example.com>\nSent: Monday, 29 April 2024 09:00\n"
            "To: Owner\nSubject: Re: x\n\nPat's words.")
    assert _body_of(tmp_path, body) == "Agreed."


def test_signature_delimiter_and_signoff_block_are_stripped(tmp_path):
    assert _body_of(tmp_path, "See you soon.\n\n-- \nOwner Test\nExample Ltd\n+44 7700 900123") == "See you soon."
    (tmp_path / "b").mkdir()
    assert _body_of(tmp_path / "b", "See you soon.\n\nThanks,\nOwner Test\nExample Ltd | Somewhere\nhttps://example.com") \
        == "See you soon.\n\nThanks,"


def test_sent_from_phone_and_legal_footer_are_stripped(tmp_path):
    body = ("Running late.\n\nSent from my iPhone\n\n"
            "This email is confidential and intended solely for the addressee. If you have received this "
            "email in error please delete it.")
    assert _body_of(tmp_path, body) == "Running late."


def test_html_only_body_becomes_text_without_quotes_or_signature(tmp_path):
    html = ("<html><head><style>p{color:red}</style></head><body><div>Hi Sam,</div><div>Fish &amp; chips "
            "on&nbsp;Tuesday?</div><div class=\"gmail_signature\">Owner Test<br>Example Ltd</div>"
            "<div class=\"gmail_quote\"><div>On Mon, Sam wrote:</div><blockquote><div>old words</div>"
            "<blockquote>older</blockquote></blockquote></div></body></html>")
    assert _body_of(tmp_path, html=html) == "Hi Sam,\nFish & chips on Tuesday?"


def test_text_plain_is_preferred_over_html(tmp_path):
    m = _msg(body="plain version")
    m.add_alternative("<p>html version</p>", subtype="html")
    assert _records(_mbox(tmp_path, m))[0].body == "plain version"


def test_charsets_and_encoded_headers_are_decoded(tmp_path):
    m = EmailMessage()
    m["From"] = OWNER
    m["To"] = "=?utf-8?q?Zo=C3=AB_Example?= <zoe@example.com>"
    m["Subject"] = "=?iso-8859-1?q?caf=E9?="
    m["Date"] = format_datetime(datetime(2024, 5, 1, tzinfo=UTC))
    m.set_content("Café at noon? Größe: 5€", charset="iso-8859-15", cte="quoted-printable")
    (r,) = _records(_mbox(tmp_path, m))
    assert r.body == "Café at noon? Größe: 5€"
    assert r.counterparts == ("zoe@example.com",)


def test_unknown_charset_does_not_crash(tmp_path):
    raw = (b"From: owner.test@example.com\nTo: sam@example.com\nDate: Wed, 01 May 2024 10:00:00 +0000\n"
           b"Content-Type: text/plain; charset=x-no-such-charset\n\ncaf\xc3\xa9 ok\n")
    path = tmp_path / "raw.mbox"
    path.write_bytes(b"From MAILER-DAEMON Wed May  1 10:00:00 2024\n" + raw + b"\n")
    assert _records(path)[0].body == "café ok"


@pytest.mark.parametrize("attach", ["mail", "file", "inline file"])
def test_words_in_an_attachment_are_not_the_owners(tmp_path, attach):
    """They were imported as the Owner's own before 2026-12-24."""
    m = _msg(body="see what I attached")
    if attach == "mail":
        m.add_attachment(_msg(frm=FRIEND, to=OWNER, body="somebody else's words"))
    else:
        m.add_attachment("somebody else's words", filename="notes.txt", disposition="inline" if attach == "inline file" else "attachment")
    assert _records(_mbox(tmp_path, m))[0].body == "see what I attached"


@pytest.mark.parametrize("html, text", [
    ("<div>one<br>two</div><div>three</div>", "one\ntwo\nthree"),
    ("<div><div><div>one</div></div></div><div>two</div>", "one\ntwo"),
    ("<div>one</div><div><br></div><div>two</div>", "one\n\ntwo"),
    ("<div>one<br></div><div>two</div>", "one\ntwo"),
    ("<p>one</p>\n<p>two\n   and more</p>", "one\n\ntwo and more"),
    ("one<ul><li>a</li><li>b</li></ul>", "one\n\n- a\n- b"),
    ("<table><tr><td>a</td><td>b</td></tr><tr><td>c</td></tr></table>", "a b\nc"),
    ("<pre>x\n  y</pre>", "x\n  y"),
])
def test_html_keeps_the_lines_a_reader_sees(tmp_path, html, text):
    assert _records(_mbox(tmp_path, _msg(html=html)))[0].body == text


LONG = "This sentence is long enough that a mail program breaks it into two lines, which nobody typed, and it ends here."


def test_a_line_break_of_the_mail_program_is_taken_out_and_the_owners_kept(tmp_path):
    cut = LONG.rindex(" ", 0, 79)
    wrapped = f"{LONG[:cut]}\n{LONG[cut + 1:]}\nSecond line of mine\n- a point"
    want = f"{LONG}\nSecond line of mine\n- a point"
    assert _records(_mbox(tmp_path, _msg(body=wrapped), name="plain.mbox"))[0].body == want
    m = _msg(body=wrapped)
    m.add_alternative(f"<div>{LONG}</div><div>Second line of mine</div><div>- a point</div>", subtype="html")
    assert _records(_mbox(tmp_path, m, name="both.mbox"))[0].body == want


def test_the_html_version_settles_whose_break_it_is(tmp_path):
    """The first line is 74 characters long, so the next word would not have fitted: only the HTML shows that the Owner pressed Enter."""
    first, second = "word " * 14 + "last", "Congratulations to you both"
    m = _msg(body=f"{first}\n{second}")
    m.add_alternative(f"<div>{first}</div><div>{second}</div>", subtype="html")
    assert _records(_mbox(tmp_path, m))[0].body == f"{first}\n{second}"


def test_a_line_that_starts_with_from_is_kept_and_a_quoted_one_is_not(tmp_path):
    def body(n: int, text: str) -> str:
        return _records(_mbox(tmp_path, _msg(body=text), name=f"{n}.mbox"))[0].body

    assert body(1, "Two things.\nFrom my side all is ready.") == "Two things.\nFrom my side all is ready."
    quoted = "ok\n\nOn Mon, 1 Jan 2024 at 10:00, Sam <sam@example.com> wrote:\nFrom his side not"
    assert body(2, quoted) == "ok"
    assert body(3, "agreed\n>From his side\n> not yet") == "agreed"


# --- threads, counterparts, privacy, hash ------------------------------------------------

def test_thread_uses_gmail_thread_id_else_reference_root(tmp_path):
    a = _msg(body="a", headers={"X-GM-THRID": "1796000000000000001"})
    b = _msg(body="b", headers={"X-GM-THRID": "1796000000000000001"}, subject="Re: Lunch")
    root = "<root-1@example.com>"
    c = _msg(body="c", headers={"References": f"{root} <mid-2@example.com>", "In-Reply-To": "<mid-2@example.com>"}, mid="<mid-3@example.com>")
    d = _msg(body="d", headers={"In-Reply-To": root}, mid="<mid-4@example.com>")
    e = _msg(body="e", mid="<mid-5@example.com>")
    ra, rb, rc, rd, re_ = _records(_mbox(tmp_path, a, b, c, d, e))
    assert ra.thread_ref == rb.thread_ref == "gmail:t:1796000000000000001"
    assert rc.thread_ref == rd.thread_ref and rc.thread_ref.startswith("gmail:r:")
    assert re_.thread_ref not in (rc.thread_ref, ra.thread_ref)


def test_counterparts_are_the_human_recipients_and_never_the_owner(tmp_path):
    m = _msg(to="Sam Example <sam@example.com>, Owner Alt <owner.alt@example.com>",
             headers={"Cc": "Pat Example <PAT@example.com>, noreply@example.com"})
    (r,) = _records(_mbox(tmp_path, m))
    assert r.counterparts == ("sam@example.com", "pat@example.com")


def test_content_hash_is_stable_across_reimports_and_ingest_dedupes(tmp_path):
    path = _mbox(tmp_path, _msg(), _msg(body="Another one"))
    first = [r.content_hash for r in _records(path)]
    assert first == [r.content_hash for r in _records(path)]
    assert len(set(first)) == 2
    seen: set[bytes] = set()
    parsers = [GmailMboxParser(exclusions=frozenset())]
    kw = dict(owner_handles={OWNER}, tz=LONDON, seen_hashes=seen, write=lambda r: None, parsers=parsers)
    assert ingest(path, **kw).parsed == 2
    again = ingest(path, **kw)
    assert (again.parsed, again.duplicate) == (0, 2)


def test_identical_messages_in_one_minute_keep_distinct_hashes(tmp_path):
    m1, m2 = _msg(body="ok", mid="<1@example.com>"), _msg(body="ok", mid="<1@example.com>")
    r1, r2 = _records(_mbox(tmp_path, m1, m2))
    assert r1.content_hash != r2.content_hash


# --- end to end: CLI, pseudonyms, no raw addresses ---------------------------------------

import json  # noqa: E402

from splinter.ingestion.cli import main  # noqa: E402


def _run(tmp_path: Path, mbox: Path, *extra: str) -> tuple[int, list[dict]]:
    key = tmp_path / "pseudonym.key"
    key.write_bytes(b"k" * 32)
    exclude = tmp_path / "exclude.txt"
    exclude.write_text("employer.example.org\n")
    out = tmp_path / "records.jsonl"
    code = main(["--source", "gmail", "--input", str(mbox), "--owner-address", OWNER, "--owner-address", OWNER2,
                 "--exclude", str(exclude), "--out", str(out), "--key-file", str(key), "--judge", "none", "--region", "IN", "--region", "GB", *extra])
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    return code, rows


def test_cli_writes_pseudonymised_records_and_no_raw_address_or_name(tmp_path):
    msgs = [
        _msg(body="Hi Sam, call me on 07700 900123 or mail owner.test@example.com. Ask pat@example.com too.",
             headers={"Cc": "Pat Example <pat@example.com>", "X-GM-THRID": "42"}),
        _msg(to="Boss <boss@employer.example.org>", body="Excluded"),
        _msg(frm=FRIEND, to=OWNER, body="Received"),
        _msg(body="Sam, thanks for lunch.", headers={"X-GM-THRID": "42"}, when=datetime(2024, 5, 2, 9, 0, tzinfo=UTC)),
    ]
    code, rows = _run(tmp_path, _mbox(tmp_path, *msgs))
    assert code == 0 and len(rows) == 2
    blob = json.dumps(rows, ensure_ascii=False)
    for raw in ("example.com", "sam@", "pat@", "owner.test", "07700", "Sam"):
        assert raw not in blob, raw
    row = rows[0]
    assert set(row) >= {"source_kind", "event_date", "author", "thread", "text", "quotable", "trainable", "content_hash"}
    assert (row["source_kind"], row["author"], row["quotable"], row["trainable"]) == ("gmail_message", "owner", True, True)
    assert row["thread"] == "gmail:t:42" == rows[1]["thread"]
    assert len(row["counterparts"]) == 2 and all(p.startswith("Person-") for p in row["counterparts"])
    assert row["counterparts"][0] == rows[1]["counterparts"][0]  # the same person, the same Pseudonym
    assert "<email>" in row["text"] and "<phone>" in row["text"]
    assert rows[1]["text"].startswith("Person-")


def test_cli_is_repeatable_and_requires_exclusions(tmp_path):
    mbox = _mbox(tmp_path, _msg())
    _, first = _run(tmp_path, mbox)
    _, second = _run(tmp_path, mbox)
    assert first == second and first[0]["content_hash"]
    with pytest.raises(SystemExit) as exc:
        main(["--source", "gmail", "--input", str(mbox), "--owner-address", OWNER, "--out", str(tmp_path / "x.jsonl"),
              "--key-file", str(tmp_path / "pseudonym.key"), "--judge", "none", "--region", "IN", "--region", "GB"])
    assert exc.value.code == 2 and not (tmp_path / "x.jsonl").exists()
