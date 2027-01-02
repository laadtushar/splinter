"""Ingestion tests (docs/design/2026-12-05/ingestion/tests.md). Synthetic data only."""

from __future__ import annotations

import unicodedata
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from splinter.ingestion import RawRecord, ingest
from splinter.ingestion.ingest import UnknownFormat
from splinter.ingestion.model import content_hash
from splinter.ingestion.parsers.whatsapp import WhatsAppParser
from splinter.privacy.detect import Detector
from splinter.privacy.process import RecordOut, process
from splinter.privacy.pseudonyms import Pseudonymiser

LONDON = ZoneInfo("Europe/London")
OWNER = {"Owner A"}

IOS = (
    "[03/01/2024, 21:05:33] Friend B: Messages and calls are end-to-end encrypted.\n"
    "[03/01/2024, 21:05:33] Owner A: kal milte hai?\n"
    "[03/01/2024, 21:06:10] Friend B: haan pakka\nsecond line\n"
    "[13/01/2024, 09:00:00] Owner A: <attached: 00000012-PHOTO.jpg>\n"
)
ANDROID_US = "1/13/24, 9:05 PM - Owner A: hi\n1/13/24, 9:06 PM - Friend B: ok\n"


def _write(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _run(path: Path, seen: set[bytes] | None = None, **kw):
    out: list[RawRecord] = []
    report = ingest(path, owner_handles=OWNER, tz=LONDON, seen_hashes=set() if seen is None else seen, write=out.append, **kw)
    return report, out


def test_detect_ios_and_android(tmp_path):
    assert WhatsAppParser().detect(_write(tmp_path, "a.txt", IOS))
    assert WhatsAppParser().detect(_write(tmp_path, "b.txt", ANDROID_US))
    assert not WhatsAppParser().detect(_write(tmp_path, "c.txt", "just some notes\nnothing here"))


def test_event_date_is_message_time_in_owner_zone(tmp_path):
    _, recs = _run(_write(tmp_path, "a.txt", IOS))
    assert recs[0].event_date == datetime(2024, 1, 3, 21, 5, 33, tzinfo=LONDON)


def test_month_first_export_resolved_per_chat(tmp_path):
    _, recs = _run(_write(tmp_path, "b.txt", ANDROID_US))
    assert recs[0].event_date == datetime(2024, 1, 13, 21, 5, tzinfo=LONDON)


def test_owner_author_marked_and_system_notice_dropped(tmp_path):
    _, recs = _run(_write(tmp_path, "a.txt", IOS))
    assert [r.author_role for r in recs] == ["owner", "counterpart", "owner"]
    assert all("end-to-end" not in r.body for r in recs)


def test_multiline_message_folded(tmp_path):
    _, recs = _run(_write(tmp_path, "a.txt", IOS))
    assert recs[1].body == "haan pakka\nsecond line"


def test_attachment_marker_kept(tmp_path):
    _, recs = _run(_write(tmp_path, "a.txt", IOS))
    assert recs[2].attachments == ("<attached:",)


def test_hash_normalisation():
    when = datetime(2024, 1, 3, tzinfo=LONDON)
    assert content_hash("whatsapp", "t", "a", when, "hi there  \r\nyo") == content_hash("whatsapp", "t", "a", when, "hi there\nyo")


def test_import_report_counts(tmp_path):
    report, recs = _run(_write(tmp_path, "a.txt", IOS))
    assert (report.source_kind, report.parsed, report.duplicate, report.excluded, report.failed) == ("whatsapp", 3, 0, 0, 0)
    assert len(recs) == 3


def test_reimport_is_noop(tmp_path):
    path = _write(tmp_path, "a.txt", IOS)
    seen: set[bytes] = set()
    _run(path, seen)
    report, recs = _run(path, seen)
    assert recs == [] and report.duplicate == 3


def test_ios_zip_export(tmp_path):
    z = tmp_path / "WhatsApp Chat - Friend B.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("_chat.txt", IOS)
    report, _ = _run(z)
    assert report.parsed == 3


def test_unknown_format_rejected(tmp_path):
    with pytest.raises(UnknownFormat):
        _run(_write(tmp_path, "notes.txt", "shopping list\nmilk"))


def test_employer_data_never_written(tmp_path):
    report, recs = _run(_write(tmp_path, "a.txt", IOS), is_excluded=lambda r: r.author_handle == "Friend B")
    assert report.excluded == 1
    assert all(r.author_handle != "Friend B" for r in recs)


# Android exports carry minute-precision times. Shape found on a real export (2026-12-05);
# the text here is invented.
ANDROID_REPEATS = (
    "30/10/2023, 04:18 - Owner A: ok\n"
    "30/10/2023, 04:18 - Owner A: ok\n"
    "30/10/2023, 04:19 - Friend B: <Media omitted>\n"
    "30/10/2023, 04:19 - Friend B: <Media omitted>\n"
    "30/10/2023, 04:19 - Friend B: <Media omitted>\n"
    "30/10/2023, 04:20 - Owner A: kal aata hu <This message was edited>\n"
)


def test_repeats_in_the_same_minute_are_kept(tmp_path):
    report, recs = _run(_write(tmp_path, "r.txt", ANDROID_REPEATS))
    assert report.duplicate == 0
    assert len(recs) == 6
    assert [r.ordinal for r in recs[:5]] == [0, 1, 0, 1, 2]


def test_messages_of_one_minute_keep_the_exports_order_and_their_ids(tmp_path):
    """An Android export prints minutes only. Sorted by hash inside a minute, the answer to a message became its prompt."""
    chat = "".join(f"1/13/24, 9:{5 + k // 6:02d} PM - {'Owner A' if k % 2 else 'Friend B'}: message number {k}\n" for k in range(12))
    _, recs = _run(_write(tmp_path, "o.txt", chat))
    assert {r.event_date.microsecond for r in recs} == {0} and len({r.event_date for r in recs}) == 2  # what the source printed
    assert [r.content_hash for r in recs] == [content_hash("whatsapp", r.thread_ref, r.author_handle, r.event_date, r.body, 0) for r in recs]
    rows: list[RecordOut] = []
    process(recs[::-1], detector=Detector([]), pseudonyms=Pseudonymiser(b"k" * 32), consent={r.author_handle: "full" for r in recs}
            | {"name:friend b": "full"}, write=rows.append, vault=rows.append)
    assert len(rows) == 12
    assert [r.text for r in sorted(rows, key=lambda r: r.event_date)] == [f"message number {k}" for k in range(12)]
    assert len({r.event_date.strftime("%H:%M") for r in rows}) == 2


def test_reimport_of_repeats_is_still_a_no_op(tmp_path):
    seen: set[bytes] = set()
    path = _write(tmp_path, "r.txt", ANDROID_REPEATS)
    _run(path, seen)
    report, recs = _run(path, seen)
    assert recs == [] and report.duplicate == 6


def test_export_furniture_removed_from_body(tmp_path):
    _, recs = _run(_write(tmp_path, "r.txt", ANDROID_REPEATS))
    assert recs[2].body == "" and recs[2].attachments == ("<Media omitted>",)
    assert recs[5].body == "kal aata hu"
    _, ios = _run(_write(tmp_path, "a.txt", IOS))
    assert ios[2].body == "" and ios[2].attachments == ("<attached:",)


def test_continuation_line_starting_with_colon_does_not_break_detection(tmp_path):
    # whatstk 0.10 aborts its header guess on a line that starts with ": ".
    text = "".join(f"{d:02d}/03/2024, 1{d % 10}:05 - Owner A: hi {d}\n" for d in range(1, 20))
    text += "14/03/2024, 15:00 - Friend B: details below\n: see the link\n"
    path = _write(tmp_path, "colon.txt", text)
    assert WhatsAppParser().detect(path)
    report, recs = _run(path)
    assert report.failed == 0 and len(recs) == 20
    assert recs[-1].body == "details below\n: see the link"


def test_android_narrow_space_before_am_pm(tmp_path):
    lines = [f"{d:02d}/03/24, {h}:05\u202f{ap} - Owner A: msg {d}" for d in range(1, 15) for h, ap in ((9, "am"), (10, "pm"))]
    lines += ["14/03/24, 3:00\u202fpm - Friend B: details", ": next line"]
    report, recs = _run(_write(tmp_path, "android12.txt", "\n".join(lines) + "\n"))
    assert report.failed == 0 and len(recs) == 29
    assert sorted({r.event_date.hour for r in recs}) == [9, 15, 22]


def test_author_role_ignores_unicode_form():
    from splinter.ingestion.model import author_role
    assert author_role("Café", frozenset({"Café"})) == "owner"
    assert author_role("Cafe", frozenset({"Café"})) == "counterpart"


def _android(*lines: str) -> str:
    return "".join(f"03/12/2025, 10:{i:02d} - Friend B: {b}\n" for i, b in enumerate(["hello", *lines]))


def _iphone(*lines: str) -> str:
    return "".join(f"[03/12/2025, 10:{i:02d}:00] Friend B: {b}\n" for i, b in enumerate(["hello", *lines]))


@pytest.mark.parametrize("line", [
    "null", "<Media omitted>", "<Multimedia omitido>", "<View once voice message omitted>", "live location shared",
    "location: https://maps.google.com/?q=12.9716,77.5946", "ubicación: https://maps.google.com/?q=12.9716,77.5946",
    "IMG-20251203-WA0001.jpg (file attached)", "IMG-20251203-WA0001.jpg (archivo adjunto)", "Invented CV.pdf (file attached)",
    "Waiting for this message", "You received a view once voice message. For added security, you can only open it on your phone.",
])
def test_what_android_writes_in_place_of_a_message_is_nobodys_words(tmp_path, line):
    _, recs = _run(_write(tmp_path, "a.txt", _android(line, "ok then")))
    assert [r.body for r in recs] == ["hello", "", "ok then"] and recs[1].attachments and not recs[0].attachments


@pytest.mark.parametrize("line", [
    "\u200eimage omitted", "\u200eimagen omitida", "\u200esticker weggelassen", "\u200eVoice call, \u200e5 min", "\u200eLocation: https://maps.google.com/?q=12.9716,77.5946",
    "\u200eWaiting for this message. This may take a while.", "\u200enotes.pdf • \u200e3 pages \u200edocument omitted", "notes.pdf • \u200e3 pages \u200edocument omitted",
])
def test_what_an_iphone_writes_is_known_by_its_mark_in_any_language(tmp_path, line):
    _, recs = _run(_write(tmp_path, "i.txt", _iphone(line, "ok then")))
    assert [r.body for r in recs] == ["hello", "", "ok then"] and recs[1].attachments


def test_words_typed_beside_what_whatsapp_writes_are_kept(tmp_path):
    _, recs = _run(_write(tmp_path, "i.txt", _iphone("look at this \u200eimage omitted", "fixed \u200e<Este mensaje fue editado>",
                                                      "\u200ePOLL:\nWhere do we eat?\n\u200eOPTION: Here (\u200e2 votes)")))
    assert [r.body for r in recs] == ["hello", "look at this", "fixed", "Where do we eat?"]
    _, recs = _run(_write(tmp_path, "a.txt", _android("IMG-20251203-WA0001.jpg (file attached)\nlook at this")))
    assert recs[1].body == "look at this" and recs[1].attachments == ("(file attached)",)


@pytest.mark.parametrize("line", ["null and void", "that is null", "i <3 you", "a < b and c > d", "location: the old harbour", "image omitted from the slides",
                                  "video call karte hai", "Waiting for this message since morning"])
def test_a_typed_line_that_looks_like_one_of_them_is_kept(tmp_path, line):
    for name, chat in (("a.txt", _android(line)), ("i.txt", _iphone(line))):
        _, recs = _run(_write(tmp_path, name, chat))
        assert recs[1].body == line and not recs[1].attachments


def test_the_iphones_mark_before_a_message_or_a_name_does_not_become_part_of_either(tmp_path):
    chat = "[03/12/2025, 10:00:00] Friend B: hello\n\u200e[03/12/2025, 10:01:00] Friend B: \u200e<attached: 00000012-PHOTO.jpg>\n[03/12/2025, 10:02:00] \u200eFriend B: bye\n"
    _, recs = _run(_write(tmp_path, "m.txt", chat))
    assert [(r.author_handle, r.body) for r in recs] == [("Friend B", "hello"), ("Friend B", ""), ("Friend B", "bye")]
    assert recs[1].attachments == ("<attached:",)


@pytest.mark.parametrize("line", ["This message was deleted", "यह मैसेज डिलीट कर दिया गया है", "आपने यह मैसेज डिलीट किया", "हा मेसेज हटविण्यात आला.",
                                  "तुम्ही हा मेसेज हटवला", "Se eliminó este mensaje.", "Eliminaste este mensaje"])
def test_a_deleted_message_is_left_out_in_every_known_language_and_no_other_id_changes(tmp_path, line):
    """Left out like the English one on both phones, accents written either way. The messages around it keep their ids."""
    for make in (_android, _iphone):
        for text in (line, unicodedata.normalize("NFD", line), f"\u200e{line}"):
            _, recs = _run(_write(tmp_path, "d.txt", make(text, "ok then")))
            assert [r.body for r in recs] == ["hello", "ok then"]
            _, typed = _run(_write(tmp_path, "d.txt", make("something typed", "ok then")))
            assert [r.content_hash for r in recs] == [typed[0].content_hash, typed[2].content_hash]


@pytest.mark.parametrize("line", ["Eliminaste este mensaje?", "por qué dice Se eliminó este mensaje", "Se eliminó este mensaje, qué era", "आपने यह मैसेज डिलीट किया क्या",
                                  "हा मेसेज हटवण्यात आला का"])
def test_words_about_a_deleted_message_stay(tmp_path, line):
    _, recs = _run(_write(tmp_path, "d.txt", _android(line)))
    assert recs[1].body == line
