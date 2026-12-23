"""One conversation has one name (modularity review of 2026-12-23, issue 1). The name is part of every `content_hash`, so the
same chat imported by two programs shares no id, and only a comparison of whole conversations can tell."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from splinter.eval.freeze_input import RecordsError, load_ingested, refuse_doubled
from splinter.ingestion.model import content_hash

T0 = datetime(2026, 1, 5, 18, 0, tzinfo=timezone.utc)


def chat(name: str, first: int, last: int, *, tz=timezone.utc) -> list[tuple[str, datetime, str, str]]:
    """Messages `first` to `last` of one invented chat, one a minute, under the conversation name `name`."""
    return [(name, (T0 + timedelta(minutes=n)).astimezone(tz), "owner" if n % 2 else "Person-aaaaaaaa", f"zq line {n}") for n in range(first, last)]


@pytest.mark.parametrize("copy", [
    chat("whatsapp-7", 0, 10),  # the same export
    chat("whatsapp-7", 0, 40),  # a fresh, longer export of it
    chat("whatsapp-7", 4, 30),  # exports that overlap
    chat("whatsapp-7", 0, 10, tz=timezone(timedelta(hours=5, minutes=30))),  # the same moments written in another zone
])
def test_the_same_chat_under_two_names_is_refused_without_showing_it(copy):
    with pytest.raises(RecordsError) as e:
        refuse_doubled([*chat("Person-aaaaaaaa", 0, 10), *copy])
    assert "twice under two names" in str(e.value) and "zq" not in str(e.value) and "whatsapp-7" not in str(e.value)


def test_honest_repeats_are_not_refused():
    a, b = chat("Person-aaaaaaaa", 0, 30), chat("Person-bbbbbbbb", 100, 130)
    greeting = [(t, T0, "owner", "happy new year") for t in ("Person-cccccccc", "Person-dddddddd")]  # two chats of one message each
    refuse_doubled([*a, *b, *greeting])
    refuse_doubled([*a, *b, *(("Person-bbbbbbbb", when, who, text) for _, when, who, text in a[:9])])  # 9 of 30 and of 39
    refuse_doubled(a + a)  # one name: the ids decide, not this rule


def test_the_reader_of_every_later_step_refuses_the_file(tmp_path):
    def lines(messages):
        return "".join(json.dumps({"content_hash": content_hash("whatsapp", t, who, when, text).hex(), "event_date": when.isoformat(),
                                   "source_kind": "whatsapp", "author": who, "thread": t, "text": text, "quotable": True}) + "\n"
                       for t, when, who, text in messages)

    path = tmp_path / "ingested.jsonl"
    path.write_text(lines(chat("Person-aaaaaaaa", 0, 10)), encoding="utf-8")
    assert len(load_ingested(path)) == 10
    path.write_text(lines([*chat("Person-aaaaaaaa", 0, 10), *chat("whatsapp-7", 0, 10)]), encoding="utf-8")
    with pytest.raises(RecordsError, match="twice under two names"):
        load_ingested(path)
