"""Instagram DM ingestion tests. Synthetic data only: names and text are invented."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from splinter.ingestion import RawRecord, ingest
from splinter.ingestion.parsers import registry
from splinter.ingestion.parsers.instagram import InstagramParser

LONDON = ZoneInfo("Europe/London")
OWNER = {"Test Owner"}
THREAD = "inbox/testfriend_123"
T0 = 1_704_315_933_000  # 2024-01-03 21:05:33 UTC


def _moji(text: str) -> str:
    """Write text the way Meta does: UTF-8 bytes as Latin-1 code points."""
    return text.encode("utf-8").decode("latin-1")


def _msg(sender: str, ms: int, content: str | None = None, **extra) -> dict:
    m: dict = {"sender_name": _moji(sender), "timestamp_ms": ms, "is_geoblocked_for_viewer": False}
    if content is not None:
        m["content"] = _moji(content)
    m.update(extra)
    return m


def _file(messages: list[dict]) -> dict:
    return {
        "participants": [{"name": _moji("Test Friend")}, {"name": _moji("Test Owner")}],
        "messages": messages,
        "title": _moji("Test Friend"),
        "is_still_participant": True,
        "thread_path": THREAD,
    }


# Newest-first, as Meta writes it: message_1.json holds the newest messages.
NEWER = [
    _msg("Test Owner", T0 + 60_000, "same here"),
    _msg("Test Owner", T0 + 50_000, "same here"),
    _msg("Test Friend", T0 + 40_000, "Liked a message"),
    _msg("Test Friend", T0 + 30_000, "Test Friend sent an attachment.", share={"link": "https://example.invalid/p/1"}),
    _msg("Test Friend", T0 + 20_000, "Reacted 😂 to your message"),
    _msg("Test Owner", T0 + 10_000, "ok"),
    _msg("Test Owner", T0 + 10_000, "ok"),
]
OLDER = [
    _msg("Test Friend", T0 + 5_000, "na, the café 🙂"),
    _msg("Test Friend", T0 + 3_000, photos=[{"uri": "photo.jpg", "creation_timestamp": 1}]),
    _msg("Test Owner", T0, "coffee later?"),
]


def _export(tmp_path: Path, files: list[list[dict]] | None = None) -> Path:
    folder = tmp_path / "testfriend_123"
    folder.mkdir()
    for i, messages in enumerate(files or [NEWER, OLDER], start=1):
        (folder / f"message_{i}.json").write_text(json.dumps(_file(messages)), encoding="utf-8")
    return folder


def _run(path: Path, seen: set[bytes] | None = None):
    out: list[RawRecord] = []
    report = ingest(path, owner_handles=OWNER, tz=LONDON, seen_hashes=set() if seen is None else seen, write=out.append)
    return report, out


def test_detect_folder_and_first_file(tmp_path):
    folder = _export(tmp_path)
    assert InstagramParser().detect(folder)
    assert InstagramParser().detect(folder / "message_1.json")
    assert not InstagramParser().detect(folder / "message_2.json")
    other = tmp_path / "other"
    other.mkdir()
    (other / "message_1.json").write_text(json.dumps({"title": "x"}), encoding="utf-8")
    assert not InstagramParser().detect(other)
    (other / "message_1.json").write_text("not json", encoding="utf-8")
    assert not InstagramParser().detect(other)
    assert not InstagramParser().detect(tmp_path)


def test_registered_and_routed_by_ingest(tmp_path):
    assert any(isinstance(p, InstagramParser) for p in registry())
    report, _ = _run(_export(tmp_path))
    assert report.source_kind == "instagram" and report.failed == 0


def test_time_order_across_files(tmp_path):
    _, recs = _run(_export(tmp_path))
    assert [r.body for r in recs] == ["coffee later?", "", "na, the café 🙂", "ok", "ok", "", "same here", "same here"]
    assert [r.event_date for r in recs] == sorted(r.event_date for r in recs)


def test_event_date_is_the_instant_in_owner_zone(tmp_path):
    _, recs = _run(_export(tmp_path))
    assert recs[0].event_date == datetime(2024, 1, 3, 21, 5, 33, tzinfo=timezone.utc)
    assert recs[0].event_date.tzinfo is LONDON


def test_mojibake_fixed(tmp_path):
    _, recs = _run(_export(tmp_path))
    assert recs[2].body == "na, the café 🙂"
    assert recs[2].author_handle == "Test Friend"


def test_system_lines_skipped_and_media_kept_as_attachments(tmp_path):
    _, recs = _run(_export(tmp_path))
    assert all("Liked a message" not in r.body and "Reacted" not in r.body for r in recs)
    assert all("sent an attachment" not in r.body for r in recs)
    assert recs[1].attachments == ("photos",) and recs[1].body == ""
    assert recs[5].attachments == ("share",) and recs[5].body == ""


@pytest.mark.parametrize("line,kept", [
    ("friend.b reacted ❤️ to your message", False), ("friend.b liked a message", False), ("You changed the theme to Invented", False),
    ("You added Kiran Mock to the group.", False), ("You requested friend.b's location.", False),
    ("You can now call each other and see information such as Activity Status and when you've read messages.", False),
    ("I liked a message from her", True), ("they changed the theme to something sad", True), ("she reacted badly to your message yesterday", True),
])
def test_a_notice_is_dropped_whoever_it_names_and_a_sentence_like_it_is_kept(tmp_path, line, kept):
    folder = tmp_path / "friendb_1"
    folder.mkdir()
    message = {"sender_name": "Friend B", "timestamp_ms": 1704315933000, "content": line.encode("utf-8").decode("latin-1")}
    (folder / "message_1.json").write_text(json.dumps({"participants": [{"name": "Friend B"}, {"name": "Owner A"}], "messages": [message], "thread_path": "inbox/friendb_1"}))
    recs = [r for r in InstagramParser().parse(folder, frozenset(OWNER), LONDON)]
    assert [r.body for r in recs] == ([line] if kept else [])


def test_owner_role_and_thread_ref(tmp_path):
    _, recs = _run(_export(tmp_path))
    assert [r.author_role for r in recs] == ["owner", "counterpart", "counterpart", "owner", "owner", "counterpart", "owner", "owner"]
    assert {r.thread_ref for r in recs} == {THREAD}
    assert {r.source_kind for r in recs} == {"instagram"}


def test_identical_messages_in_one_ms_get_distinct_ordinals(tmp_path):
    report, recs = _run(_export(tmp_path))
    assert report.duplicate == 0
    assert [r.ordinal for r in recs if r.body == "ok"] == [0, 1]
    # Different instants are different keys, so "same here" twice starts over at 0.
    assert [r.ordinal for r in recs if r.body == "same here"] == [0, 0]


def test_reimport_gives_identical_hashes_and_is_a_no_op(tmp_path):
    folder = _export(tmp_path)
    seen: set[bytes] = set()
    _, first = _run(folder, seen)
    _, again = _run(folder, set())
    assert [r.content_hash for r in first] == [r.content_hash for r in again]
    report, recs = _run(folder, seen)
    assert recs == [] and report.duplicate == len(first)


def test_unreadable_part_reported_and_rest_parsed(tmp_path):
    folder = _export(tmp_path)
    (folder / "message_2.json").write_text("{broken", encoding="utf-8")
    report, recs = _run(folder)
    assert report.failed == 1
    assert [r.body for r in recs] == ["ok", "ok", "", "same here", "same here"]


def test_owner_handle_matches_in_any_unicode_form(tmp_path):
    # Instagram writes the precomposed U+095C; the Owner types the decomposed U+0921 U+093C.
    written, typed = "डड़", "डड़"
    path = _export(tmp_path, [[_msg(written, T0, "hi"), _msg("Test Friend", T0 + 1_000, "yo")]])
    recs = [r for r in InstagramParser().parse(path, frozenset({typed}), LONDON) if isinstance(r, RawRecord)]
    assert [r.author_role for r in sorted(recs, key=lambda r: r.event_date)] == ["owner", "counterpart"]
