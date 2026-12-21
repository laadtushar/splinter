"""Control arm C's pair count: which pairs of real Owner replies each reading counts, and that only counts come out. Synthetic data only."""

from __future__ import annotations

import json

from splinter.eval import arm_c
from splinter.eval.testset import manifest_hash


def rec(n, thread, day, author, text, *, month=12, **extra):
    return {"content_hash": f"{n:064x}", "event_date": f"2026-{month:02d}-{day:02d}T10:00:00+00:00", "source_kind": "whatsapp",
            "relationship_class": "friend_one_to_one", "style_pool": "casual_chat", "quotable": True, "vault_kinds": [], "text": text,
            "thread": thread, "order": n, "author": author, **extra}


RECORDS = [
    rec(1, "th0", 1, "PERSON_A", "are you coming tonight", month=8),
    rec(2, "th0", 1, "owner", "yes see you there", month=8),  # before T: a partner, not an anchor
    rec(3, "th0", 1, "PERSON_A", "Are you   coming tonight"),
    rec(4, "th0", 1, "owner", "not this time sorry"),  # the anchor
    rec(5, "th0", 2, "PERSON_A", "did you eat yet"),
    rec(6, "th0", 2, "owner", "had a sandwich earlier"),
    rec(7, "th0", 20, "PERSON_A", "are you coming tonight"),
    rec(8, "th0", 20, "owner", "not this time sorry"),  # the anchor's words again: nothing to tell apart
    rec(9, "th0", 21, "PERSON_A", "are you coming tonight"),
    rec(10, "th0", 21, "owner", "running ten minutes late"),
    rec(11, "th0", 21, "owner", "start without me please"),  # answers the same message as 10
    rec(12, "th1", 3, "PERSON_B", "are you coming tonight"),  # another thread: never a partner
    rec(13, "th1", 3, "owner", "of course I am"),
    rec(14, "th0", 22, "owner", "this one is in the vault", vault_kinds=["health"]),
]


def manifest(*anchors):
    return {"t": "2026-12", "min_tokens": 3, "items": [{"kind": "style_pairwise", "record_ids": [f"{n:064x}"]} for n in anchors]}


def run(tmp_path, capsys, anchors, *extra):
    m = manifest(*anchors)
    (tmp_path / "m.json").write_text(json.dumps(m))
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in RECORDS))
    code = arm_c.main(["count", "--manifest", str(tmp_path / "m.json"), "--expect-sha256", manifest_hash(m), "--records", str(tmp_path / "r.jsonl"), *extra])
    return code, capsys.readouterr()


def cell(anchors, pairs, post):
    return {"anchors": anchors, "pairs": pairs, "anchors_with_partner_at_or_after_t": post}


def test_the_count_by_reading_and_gap(tmp_path, capsys):
    (tmp_path / "roster.jsonl").write_text('{"rater_id": "g0", "group": "grantee", "threads": ["th0"]}\n'
                                           '{"rater_id": "g1", "group": "grantee", "threads": ["th1"]}\n'
                                           '{"rater_id": "s0", "group": "stranger", "threads": []}\n')
    code, out = run(tmp_path, capsys, (4, 13), "--roster", str(tmp_path / "roster.jsonl"))
    assert code == 0
    report = json.loads(out.out)
    every = report["all"]
    assert every["frozen_style_items"] == 2
    # same words asked: replies 2 (August), 10 and 11 (20 days later); 8 says what the anchor says
    assert every["same_prompt"]["gap_0d"] == cell(1, 3, 1) and every["same_prompt"]["gap_30d"] == cell(1, 1, 0)
    # any message of the thread: 6 (one day later) as well
    assert every["same_thread"]["gap_0d"] == cell(1, 4, 1) and every["same_thread"]["gap_7d"] == cell(1, 3, 1)
    assert set(report["by_grantee"]) == {"g0", "g1"} and report["by_grantee"]["g1"]["same_thread"]["gap_0d"] == cell(0, 0, 0)
    assert not any(r["text"] in out.out or r["thread"] in out.out for r in RECORDS)


def test_a_records_file_without_a_frozen_item_is_refused(tmp_path, capsys):
    code, out = run(tmp_path, capsys, (4, 99))
    assert code == 2 and "1 of 2" in out.err and "tonight" not in out.err
