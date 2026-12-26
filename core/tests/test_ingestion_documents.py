"""Ingestion tests for the Owner's documents (docs/design/2026-12-05/ingestion). Synthetic data only."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from splinter.ingestion import RawRecord, ingest
from splinter.ingestion.parsers import ParseError, registry
from splinter.ingestion.parsers.documents import DocumentsParser, paragraphs
from splinter.privacy.detect import Detector
from splinter.privacy.process import RecordOut, process
from splinter.privacy.pseudonyms import Pseudonymiser

LONDON = ZoneInfo("Europe/London")
OWNER = {"Owner A", "Owner B"}
IST = timezone(timedelta(hours=5, minutes=30))

LETTER = (
    "Dear hiring team,\n"
    "\n"
    "I build data pipelines that\nrun every night.\n"
    "   \n"
    "\t\n"
    "---\n"
    "\n"
    "* * *\n"
    "\n"
    "Thank you for reading.\n"
)


def _folder(tmp_path: Path, files: dict[str, bytes | str], index: list) -> Path:
    for name, content in files.items():
        data = content.encode("utf-8") if isinstance(content, str) else content
        (tmp_path / name).write_bytes(data)
    (tmp_path / "documents.json").write_text(json.dumps(index), encoding="utf-8")
    return tmp_path


def _entry(name: str, created: str | None = "2023-04-02T10:15:00+05:30", modified: str | None = None) -> dict:
    e = {"file": name, "title": name.removesuffix(".txt"), "modified": modified or "2023-04-02T10:15:00+05:30"}
    if created is not None:
        e["created"] = created
    return e


def _run(path: Path, seen: set[bytes] | None = None):
    out: list[RawRecord] = []
    report = ingest(path, owner_handles=OWNER, tz=LONDON, seen_hashes=set() if seen is None else seen, write=out.append)
    return report, out


def test_paragraph_split_and_rule_only_paragraph_dropped(tmp_path):
    report, recs = _run(_folder(tmp_path, {"letter.txt": LETTER}, [_entry("letter.txt")]))
    assert [r.body for r in recs] == [
        "Dear hiring team,",
        "I build data pipelines that\nrun every night.",
        "Thank you for reading.",
    ]
    assert (report.source_kind, report.parsed, report.failed) == ("document", 3, 0)


def test_record_fields(tmp_path):
    _, recs = _run(_folder(tmp_path, {"letter.txt": LETTER}, [_entry("letter.txt")]))
    r = recs[0]
    assert r.event_date == datetime(2023, 4, 2, 10, 15, tzinfo=IST)
    assert r.event_date.tzinfo is not None
    assert (r.source_kind, r.author_role, r.author_handle, r.thread_ref) == ("document", "owner", "Owner A", "letter.txt")


def test_handle_defaults_to_owner_without_handles(tmp_path):
    folder = _folder(tmp_path, {"letter.txt": LETTER}, [_entry("letter.txt")])
    recs = list(DocumentsParser().parse(folder, frozenset(), LONDON))
    assert {r.author_handle for r in recs} == {"owner"}


def test_bom_and_utf16_decoding(tmp_path):
    text = "Première ligne.\r\n\r\nSecond paragraph."
    files = {
        "bom.txt": b"\xef\xbb\xbf" + text.encode("utf-8"),
        "le.txt": text.encode("utf-16"),  # Python writes a BOM in native (little-endian) order
        "be.txt": b"\xfe\xff" + text.encode("utf-16-be"),
    }
    report, recs = _run(_folder(tmp_path, files, [_entry(n) for n in files]))
    assert report.failed == 0
    for name in files:
        assert [r.body for r in recs if r.thread_ref == name] == ["Première ligne.", "Second paragraph."]


def test_missing_or_bad_date_fails_that_file_only(tmp_path):
    files = {"good.txt": "Kept.", "none.txt": "Lost.", "naive.txt": "Lost.", "junk.txt": "Lost."}
    index = [_entry("good.txt"), _entry("none.txt", None), _entry("naive.txt", "2023-04-02T10:15:00"), _entry("junk.txt", "soon")]
    index.append({k: v for k, v in _entry("unknown.txt").items() if k != "modified"})
    report, recs = _run(_folder(tmp_path, files | {"unknown.txt": "Lost."}, index))
    assert [r.thread_ref for r in recs] == ["good.txt"]
    assert report.failed == 4
    assert sorted(e.split(":")[0] for e in report.errors) == ["junk.txt", "naive.txt", "none.txt", "unknown.txt"]


def test_an_edited_document_is_dated_by_its_last_change_and_keeps_its_ids(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, before = _run(_folder(tmp_path / "a", {"cv.txt": LETTER}, [_entry("cv.txt")]))
    _, after = _run(_folder(tmp_path / "b", {"cv.txt": LETTER}, [_entry("cv.txt", modified="2026-11-05T09:00:00+00:00")]))
    assert [r.content_hash for r in after] == [r.content_hash for r in before]
    assert {r.dated for r in before} == {None}
    assert {r.dated for r in after} == {datetime(2026, 11, 5, 9, tzinfo=timezone.utc)}
    written: list[RecordOut] = []
    process(after, detector=Detector([]), pseudonyms=Pseudonymiser(b"k" * 32), consent={}, write=written.append, vault=written.append)
    assert {r.event_date for r in written} == {datetime(2026, 11, 5, 9, tzinfo=timezone.utc)}


def test_file_not_in_index_fails(tmp_path):
    report, recs = _run(_folder(tmp_path, {"good.txt": "Kept.", "stray.txt": "Lost."}, [_entry("good.txt")]))
    assert [r.thread_ref for r in recs] == ["good.txt"]
    assert report.failed == 1 and report.errors[0].startswith("stray.txt")


def test_listed_file_missing_from_folder_fails(tmp_path):
    report, recs = _run(_folder(tmp_path, {"good.txt": "Kept."}, [_entry("good.txt"), _entry("gone.txt")]))
    assert len(recs) == 1 and report.failed == 1 and report.errors[0].startswith("gone.txt")


def test_identical_paragraphs_get_distinct_ordinals(tmp_path):
    text = "Best,\n\nMiddle.\n\nBest,\n\nBest,"
    report, recs = _run(_folder(tmp_path, {"a.txt": text}, [_entry("a.txt")]))
    assert [(r.body, r.ordinal) for r in recs] == [("Best,", 0), ("Middle.", 0), ("Best,", 1), ("Best,", 2)]
    assert len({r.content_hash for r in recs}) == 4 and report.duplicate == 0


def test_reimport_hashes_identical(tmp_path):
    folder = _folder(tmp_path, {"a.txt": LETTER, "b.txt": "One.\n\nOne."}, [_entry("a.txt"), _entry("b.txt")])
    seen: set[bytes] = set()
    first, recs1 = _run(folder, seen)
    second, recs2 = _run(folder, seen)
    _, recs3 = _run(folder)
    assert [r.content_hash for r in recs1] == [r.content_hash for r in recs3]
    assert (first.parsed, second.parsed, second.duplicate) == (5, 0, 5)
    assert recs2 == []


def test_detect(tmp_path):
    p = DocumentsParser()
    good = tmp_path / "good"
    good.mkdir()
    assert p.detect(_folder(good, {"a.txt": "x"}, [_entry("a.txt")]))
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.txt").write_text("x", encoding="utf-8")
    assert not p.detect(plain)  # no index
    other = tmp_path / "other"
    other.mkdir()
    (other / "documents.json").write_text(json.dumps({"file": "a.txt"}), encoding="utf-8")
    assert not p.detect(other)  # not a list
    nodates = tmp_path / "nodates"
    nodates.mkdir()
    assert not p.detect(_folder(nodates, {}, [{"file": "a.txt", "title": "t"}]))
    assert not p.detect(good / "a.txt")  # a file, not a folder
    assert any(isinstance(x, DocumentsParser) for x in registry())


def test_unreadable_index_is_one_parse_error(tmp_path):
    (tmp_path / "documents.json").write_text("[not json", encoding="utf-8")
    items = list(DocumentsParser().parse(tmp_path, frozenset(OWNER), LONDON))
    assert len(items) == 1 and isinstance(items[0], ParseError)


def test_paragraphs_keeps_non_latin_words():
    assert paragraphs("नमस्ते\n\n___\n\n#\n\n2023") == ["नमस्ते", "2023"]
