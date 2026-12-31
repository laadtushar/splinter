"""Ingestion of the Owner's elicited answers (pre-registration Amendment 1g, item 6). Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from splinter.ingestion.parsers import ParseError, registry
from splinter.ingestion.parsers.elicitation import FILE_NAME, ElicitationParser, body_of

LONDON = ZoneInfo("Europe/London")
OWNER = frozenset({"Owner A"})
AT = "2027-01-20T19:05:00+00:00"

RATING = {"id": "syn-r1", "instrument": "syn-scale", "kind": "rating", "frame": "describes", "prompt": "Enjoy synthetic puzzles.",
          "answer": "Moderately Accurate", "n": 4, "points": 5, "at": AT}
LIKE = RATING | {"id": "syn-r2", "frame": "like", "prompt": "It is important to them to keep synthetic gardens.", "answer": "Like me",
                 "n": 5, "points": 6}
CHOICE = {"id": "syn-c1", "instrument": "syn-attitudes", "kind": "choice", "prompt": "On a free synthetic evening",
          "options": ["read a novel", "walk by the canal"], "answer": "walk by the canal", "at": AT}
INTERVIEW = {"id": "syn-i1", "instrument": "interview", "kind": "interview", "prompt": "Walk me through last Saturday.",
             "answer": "Slept late, then a long synthetic walk.\r\nCooked dal in the evening.  ", "at": "2027-01-21T21:00:00+05:30"}


def _folder(tmp_path: Path, lines: list) -> Path:
    (tmp_path / FILE_NAME).write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines), encoding="utf-8")
    return tmp_path


def _parse(path: Path):
    return list(ElicitationParser().parse(path, OWNER, LONDON))


def test_each_answer_is_one_owner_record_with_the_fixed_wording(tmp_path):
    out = _parse(_folder(tmp_path, [RATING, LIKE, CHOICE, INTERVIEW]))
    assert not [x for x in out if isinstance(x, ParseError)]
    assert [r.body for r in out] == [
        'Asked how well "Enjoy synthetic puzzles." describes me, I answered: Moderately Accurate (4 of 5).',
        'Asked how much "It is important to them to keep synthetic gardens." is like me, I answered: Like me (5 of 6).',
        'Asked "On a free synthetic evening", between "read a novel" and "walk by the canal", I chose: "walk by the canal".',
        'Asked "Walk me through last Saturday.", I answered:\nSlept late, then a long synthetic walk.\nCooked dal in the evening.',
    ]
    assert {r.author_role for r in out} == {"owner"} and {r.author_handle for r in out} == {"Owner A"}
    assert [r.thread_ref for r in out] == ["syn-scale", "syn-scale", "syn-attitudes", "interview"]
    assert out[3].event_date.utcoffset().total_seconds() == 5.5 * 3600  # the answer's own time, never the import time
    assert len({r.content_hash for r in out}) == 4


def test_a_reimport_gives_the_same_hashes(tmp_path):
    path = _folder(tmp_path, [RATING, CHOICE])
    assert [r.content_hash for r in _parse(path)] == [r.content_hash for r in _parse(path)]


@pytest.mark.parametrize("bad", [
    RATING | {"at": "2027-01-20T19:05:00"},                  # naive time: refused, not guessed
    RATING | {"n": 6},                                       # off the scale
    RATING | {"n": True},                                    # a bool is not a point
    RATING | {"frame": "agree"},
    {k: v for k, v in RATING.items() if k != "prompt"},
    CHOICE | {"answer": "take a nap"},                       # not one of the options
    CHOICE | {"options": ["only one"]},
    INTERVIEW | {"kind": "trait_score"},                     # no other kinds: trait scores never become Records
    INTERVIEW | {"answer": "   "},
    "{not json", "[1, 2]",
])
def test_a_malformed_line_is_one_error_and_the_rest_continue(tmp_path, bad):
    out = _parse(_folder(tmp_path, [RATING | {"id": "ok-1"}, bad, CHOICE]))
    errors = [x for x in out if isinstance(x, ParseError)]
    assert len(errors) == 1 and "line 2" in str(errors[0])
    assert len(out) == 3


def test_an_item_answered_twice_is_refused(tmp_path):  # retest answers must never become a second Record
    out = _parse(_folder(tmp_path, [RATING, RATING | {"answer": "Accurate", "n": 5}]))
    assert isinstance(out[1], ParseError) and "twice" in str(out[1])


def test_body_of_never_echoes_fields_it_does_not_use():
    assert "syn-scale" not in body_of(RATING) and "syn-r1" not in body_of(RATING)


def test_the_parser_is_registered_and_detects_only_its_own_folder(tmp_path):
    assert any(isinstance(p, ElicitationParser) for p in registry())
    assert not ElicitationParser().detect(tmp_path)
    assert ElicitationParser().detect(_folder(tmp_path, [RATING]))
    assert [type(p).__name__ for p in registry() if p.detect(tmp_path)] == ["ElicitationParser"]


def test_cli_writes_owner_records_and_refuses_gmail_only_flags(tmp_path):
    from splinter.ingestion.cli import main

    folder = tmp_path / "answers"
    folder.mkdir()
    _folder(folder, [RATING, CHOICE])
    key = tmp_path / "pseudonym.key"
    key.write_bytes(b"k" * 32)
    out = tmp_path / "records.jsonl"
    assert main(["--source", "elicitation", "--input", str(folder), "--out", str(out), "--key-file", str(key), "--judge", "none", "--region", "IN", "--region", "GB"]) == 0
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and {r["counterparts"] == [] and r["author"] == "owner" and r["source_kind"] == "elicitation" for r in rows} == {True}
    assert rows[0]["text"].startswith('Asked how well "Enjoy synthetic puzzles."')
    with pytest.raises(SystemExit):
        main(["--source", "elicitation", "--input", str(folder), "--out", str(out), "--key-file", str(key),
              "--judge", "none", "--region", "IN", "--region", "GB", "--owner-address", "a@example.com"])
