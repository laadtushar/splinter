"""LinkedIn export parser tests. Synthetic data only: invented names, example.com URLs."""

from __future__ import annotations

import csv
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from splinter.ingestion import RawRecord, ingest
from splinter.ingestion.parsers import ParseError
from splinter.ingestion.parsers.linkedin import LinkedInParser

LONDON = ZoneInfo("Europe/London")
OWNER = {"Test Owner"}

MSG_HEADER = [
    "CONVERSATION ID", "CONVERSATION TITLE", "FROM", "SENDER PROFILE URL", "TO",
    "RECIPIENT PROFILE URLS", "DATE", "SUBJECT", "CONTENT", "FOLDER", "ATTACHMENTS",
]


def _msg(conv, sender, to, date, content, subject="", folder="INBOX"):
    return [conv, "", sender, "https://example.com/in/sender", to, "https://example.com/in/to", date, subject, content, folder, ""]


MESSAGES = [
    # Newest first, as the export writes them.
    _msg("conv-1", "Test Owner", "Test Recruiter", "2024-05-02 09:00:00 UTC", "Thanks, Tuesday works.\nSee you then.", "Role at Example Co"),
    _msg("conv-1", "Test Recruiter", "Test Owner", "2024-05-01 10:22:33 UTC",
         "<p>Hi there,</p><p>Fish &amp; chips&nbsp;on <strong>Tuesday</strong>?<br>Let me know.</p>", "Role at Example Co", "ARCHIVE"),
    _msg("conv-2", "Test Recruiter", "Test Owner", "2024-05-03 08:00:00 UTC", "", folder=""),
    _msg("conv-2", "Test Recruiter", "Test Owner", "not a date", "broken row"),
    _msg("conv-2", "Test Recruiter", "Test Owner", "2024-05-04 08:00:00 UTC", "still here"),
]
SHARES = [
    ["Date", "ShareLink", "ShareCommentary", "SharedUrl", "MediaUrl", "Visibility"],
    ["2024-04-01 12:30:00", "https://example.com/feed/update/1", 'First line."\n""\n"Second para.', "", "", "MEMBER_NETWORK"],
    ["2024-04-02 12:30:00", "https://example.com/feed/update/2", "", "https://example.com/a", "", "MEMBER_NETWORK"],
]
COMMENTS = [
    ["Date", "Link", "Message"],
    ["2024-04-05 07:15:00", "https://example.com/feed/update/9", "Great write-up, thanks for sharing."],
]


def _write_csv(path: Path, rows: list[list[str]], bom: bool = False) -> None:
    with path.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)


def _export(tmp_path: Path) -> Path:
    d = tmp_path / "li"
    d.mkdir()
    _write_csv(d / "messages.csv", [MSG_HEADER, *MESSAGES], bom=True)
    _write_csv(d / "Shares.csv", SHARES)
    _write_csv(d / "Comments.csv", COMMENTS)
    return d


def _run(path: Path, seen: set[bytes] | None = None):
    out: list[RawRecord] = []
    report = ingest(path, owner_handles=OWNER, tz=LONDON, seen_hashes=set() if seen is None else seen, write=out.append)
    return report, out


def _kind(recs: list[RawRecord], kind: str) -> list[RawRecord]:
    return [r for r in recs if r.source_kind == kind]


def test_detect_export_dir(tmp_path):
    d = _export(tmp_path)
    assert LinkedInParser().detect(d)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert not LinkedInParser().detect(empty)
    other = tmp_path / "other"
    other.mkdir()
    _write_csv(other / "messages.csv", [["a", "b"], ["1", "2"]])
    assert not LinkedInParser().detect(other)
    assert not LinkedInParser().detect(d / "messages.csv")


def test_ingest_picks_linkedin_and_reports_counts(tmp_path):
    report, recs = _run(_export(tmp_path))
    assert (report.source_kind, report.parsed, report.failed) == ("linkedin", 5, 1)
    assert "line" in report.errors[0]


def test_owner_and_counterpart_roles(tmp_path):
    _, recs = _run(_export(tmp_path))
    msgs = _kind(recs, "linkedin_message")
    assert [(r.author_handle, r.author_role) for r in msgs] == [
        ("Test Recruiter", "counterpart"),
        ("Test Owner", "owner"),
        ("Test Recruiter", "counterpart"),
    ]
    assert msgs[0].thread_ref == "conv-1"


def test_html_stripped_entities_unescaped_subject_once(tmp_path):
    _, recs = _run(_export(tmp_path))
    first, reply = _kind(recs, "linkedin_message")[:2]
    assert first.body == "Role at Example Co\nHi there,\nFish & chips on Tuesday?\nLet me know."
    # Same subject on the reply: not repeated; the multi-line CSV field keeps its line break.
    assert reply.body == "Thanks, Tuesday works.\nSee you then."


def test_bom_does_not_break_first_column(tmp_path):
    d = _export(tmp_path)
    assert (d / "messages.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    _, recs = _run(d)
    assert {r.thread_ref for r in _kind(recs, "linkedin_message")} == {"conv-1", "conv-2"}


def test_date_is_aware_utc(tmp_path):
    _, recs = _run(_export(tmp_path))
    assert _kind(recs, "linkedin_message")[0].event_date == datetime(2024, 5, 1, 10, 22, 33, tzinfo=UTC)
    assert _kind(recs, "linkedin_post")[0].event_date == datetime(2024, 4, 1, 12, 30, tzinfo=UTC)
    assert all(r.event_date.tzinfo is not None for r in recs)


def test_empty_body_skipped_and_bad_date_continues(tmp_path):
    items = list(LinkedInParser().parse(_export(tmp_path), frozenset(OWNER), LONDON))
    errors = [i for i in items if isinstance(i, ParseError)]
    assert len(errors) == 1
    conv2 = [i.body for i in items if isinstance(i, RawRecord) and i.thread_ref == "conv-2"]
    assert conv2 == ["still here"]
    assert len(_kind([i for i in items if isinstance(i, RawRecord)], "linkedin_post")) == 1


def test_posts_and_comments_are_owner_authored(tmp_path):
    _, recs = _run(_export(tmp_path))
    post, = _kind(recs, "linkedin_post")
    comment, = _kind(recs, "linkedin_comment")
    assert post.body == "First line.\n\nSecond para."
    assert post.thread_ref == "https://example.com/feed/update/1"
    assert comment.body == "Great write-up, thanks for sharing."
    assert comment.thread_ref == "https://example.com/feed/update/9"
    for r in (post, comment):
        assert (r.author_role, r.author_handle) == ("owner", "Test Owner")


def test_reimport_is_noop_with_identical_hashes(tmp_path):
    d = _export(tmp_path)
    seen: set[bytes] = set()
    _, first = _run(d, seen)
    report, second = _run(d, seen)
    assert (report.parsed, report.duplicate, second) == (0, len(first), [])
    again = [i for i in LinkedInParser().parse(d, frozenset(OWNER), LONDON) if isinstance(i, RawRecord)]
    assert [r.content_hash for r in again] == [r.content_hash for r in first]


def test_missing_files_are_skipped(tmp_path):
    d = tmp_path / "only-comments"
    d.mkdir()
    _write_csv(d / "Comments.csv", COMMENTS)
    report, recs = _run(d)
    assert (report.parsed, report.failed) == (1, 0)
    assert recs[0].source_kind == "linkedin_comment"


def _bodies(tmp_path: Path, *contents: str) -> list[str]:
    rows = [_msg(f"conv-{i}", "Test Recruiter", "Test Owner", f"2024-05-0{i} 08:00:00 UTC", c) for i, c in enumerate(contents, 1)]
    _write_csv(tmp_path / "messages.csv", [MSG_HEADER, *rows])
    return [r.body for r in LinkedInParser().parse(tmp_path, frozenset(OWNER), LONDON)]


def test_what_linkedin_adds_about_a_recommendation_is_nobodys_words(tmp_path):
    link = "https://www.linkedin.com/in/example/edit/recommendation/write/"
    got = _bodies(
        tmp_path,
        f"Ana sent you a recommendation\n\nReview Recommendation:\n{link}",
        f"Ana Example sent you a recommendation.\n\nReview recommendation:\n{link}",
        f"Hi Ben, would you write me a recommendation please?\n\nWrite Ana a recommendation:\n{link}",
        f"<p>Hello Ben</p><p>Write Ana a recommendation:<br>{link}</p>",
    )
    assert got == ["Hi Ben, would you write me a recommendation please?", "Hello Ben"]


def test_words_about_a_recommendation_that_a_person_typed_stay(tmp_path):
    typed = (
        "Ana sent you a recommendation",
        "Review recommendation:\nhttps://example.com/a",
        "Write Ana a recommendation: please do it today",
        "Review recommendation:\nhttps://www.linkedin.com/in/example\nWhat do you think of it?",
    )
    assert _bodies(tmp_path, *typed) == list(typed)
