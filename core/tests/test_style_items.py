"""Amendment 1f (Owner decisions of 2026-12-20): style items are the Owner's own words, own writing gets topic items, and
the style-pool stratum comes from the channel. Synthetic data only; every model call goes to `FakeAnthropic`."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import stat
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from splinter.eval import freeze_input, questions, replay as rp, strata, testset
from splinter.eval.testset import (
    KIND,
    STYLE_TOPIC_KIND,
    Candidate,
    build_manifest,
    canonical_bytes,
    choose_t,
    count_table,
    eligible,
    manifest_hash,
    nearest_prompt,
    style_frame,
)
from splinter.twin import stylepool
from twin_ask_fixtures import FakeAnthropic

UTC = timezone.utc
REPO = Path(questions.__file__).resolve().parents[4]
FRIEND, OTHER = "Person-ffffffff", "Person-gggggggg"  # invented Pseudonyms


def cand(n, when, *, author, thread="t1", order=0, rel="friend", channel="whatsapp", text=None, quotable=True):
    return Candidate(f"{n:064x}", when, channel, rel, strata.style_pool_of(channel), quotable, (),
                     text or f"some words in message {n}", thread, order, author)


def chat(months=12, per_month=3, *, rel="friend", thread="t1", first=0, start=datetime(2026, 1, 1, tzinfo=UTC)):
    """One thread: per exchange a Counterpart message, then the Owner's reply. Returns Candidates."""
    out, order = [], 0
    for m in range(months):
        for b in range(per_month):
            when = start + timedelta(days=31 * m + 7 * b)
            out.append(cand(first + 2 * order, when, author=FRIEND, thread=thread, order=2 * order, rel=rel))
            out.append(cand(first + 2 * order + 1, when + timedelta(minutes=5), author="owner", thread=thread, order=2 * order + 1, rel=rel))
            order += 1
    return out


def posts(months=12, per_month=2, *, first=50_000, start=datetime(2026, 1, 1, tzinfo=UTC)):
    return [cand(first + 10 * m + b, start + timedelta(days=31 * m + 3 + b), author="owner", thread=f"post-{m}-{b}",
                 rel=strata.OWN_WRITING, channel="linkedin_post", text=f"a long reflection on rowing number {m} {b}")
            for m in range(months) for b in range(per_month)]


# --- decision 1: a style item is an Owner reply with a prompt ------------------------------------------------------

def test_a_counterparts_message_never_enters_the_style_frame():
    cands = chat()
    frame = style_frame(cands, min_tokens=3)
    assert frame.items and all(c.author == "owner" for c in frame.items)
    assert frame.excluded["not_owner"] == sum(c.author == FRIEND for c in cands)
    assert set(frame.kinds.values()) == {KIND}
    # memory-QA anchors (devset, frozen_qa) keep `eligible` alone: the Counterpart's quotable messages stay in
    assert any(c.author == FRIEND for c in eligible(cands, min_tokens=3))


def test_an_owner_message_with_no_earlier_message_by_someone_else_has_no_prompt():
    t0 = datetime(2026, 3, 1, tzinfo=UTC)
    opener = cand(1, t0, author="owner", order=0)  # opens the thread
    follow = cand(2, t0 + timedelta(minutes=1), author="owner", order=1)  # only the Owner before it
    answer = cand(3, t0 + timedelta(minutes=2), author=FRIEND, order=2)
    reply = cand(4, t0 + timedelta(minutes=3), author="owner", order=3)
    no_thread = Candidate(f"{5:064x}", t0, "whatsapp", "friend", "casual_chat", True, (), "a message with no thread", author="owner")
    frame = style_frame([opener, follow, answer, reply, no_thread], min_tokens=3)
    assert [c.content_hash for c in frame.items] == [reply.content_hash]
    assert frame.excluded == {"ineligible_or_duplicate": 0, "not_owner": 1, "no_prompt": 3}


def test_the_prompt_rule_is_the_one_replay_items_sends():
    """Every pairwise Record of the frame gets a prompt from `replay items`, and that prompt is a Counterpart message;
    a short or non-quotable prompt still counts, as replay sends it."""
    t0 = datetime(2026, 3, 1, tzinfo=UTC)
    cands = [cand(1, t0, author=FRIEND, order=0, text="ok?", quotable=False),  # ineligible itself, still a prompt
             cand(2, t0 + timedelta(minutes=1), author="owner", order=1, text="yes that works for me"),
             cand(3, t0 + timedelta(minutes=2), author="owner", order=2, text="and see you at noon then"),
             cand(4, t0 + timedelta(minutes=3), author=OTHER, order=3, text="one more question for you"),
             cand(5, t0 + timedelta(minutes=4), author="owner", order=4, text="the answer is probably no")]
    frame = style_frame(cands, min_tokens=3)
    assert len(frame.items) == 3  # all three Owner replies have a Counterpart message before them
    rows = [{**c.__dict__, "event_date": c.event_date.isoformat()} for c in cands]
    manifest = {"items": [{"kind": KIND, "record_ids": [c.content_hash], "strata": {}} for c in frame.items]}
    built, skipped = rp.build_items(manifest, rows)
    assert skipped["no_prompt"] == 0 and len(built) == 3
    assert [b["prompt_message"] for b in built] == ["ok?", "ok?", "one more question for you"]
    assert nearest_prompt(4, cands).author == OTHER and nearest_prompt(0, cands) is None


def test_choose_t_counts_only_what_can_become_an_item():
    """With Counterpart messages counted (the old frame), a late T passes; counted on the Owner's replies alone, the
    same floor needs an earlier T, because each month holds half as many Records."""
    cands = chat(months=12, per_month=2)
    old = choose_t(count_table(eligible(cands, min_tokens=3)), floor=10, last_month_complete=True)
    new = choose_t(count_table(style_frame(cands, min_tokens=3).items), floor=10, last_month_complete=True)
    assert old.t == "2026-10"  # 3 months x 4 eligible Records = 12 >= 10
    assert new.t == "2026-08"  # 3 months x 2 Owner replies = 6 < 10: T moves back until 5 months x 2 = 10
    m = build_manifest(cands, seed=1, floor=10, total=20, min_tokens=3, last_month_complete=True).manifest
    assert m["t"] == new.t and m["version"] == testset.MANIFEST_VERSION
    assert m["frame"]["excluded"]["not_owner"] == len(cands) // 2 and m["frame"]["by_kind"] == {KIND: len(cands) // 2, STYLE_TOPIC_KIND: 0}
    owner = {c.content_hash for c in cands if c.author == "owner"}
    assert m["items"] and all(it["kind"] == KIND and set(it["record_ids"]) <= owner for it in m["items"])


def test_the_cli_counts_the_frame_and_prints_it(tmp_path, capsys):
    cands = chat(months=8) + posts(months=8)
    src = tmp_path / "records.jsonl"
    src.write_text("".join(json.dumps({**c.__dict__, "event_date": c.event_date.isoformat(), "vault_kinds": []}) + "\n" for c in cands))
    testset.main(["--records", str(src), "--counts-only", "--floor", "3", "--last-month-complete"])
    out = capsys.readouterr().out
    frame = json.loads(out.strip().splitlines()[-1].removeprefix("frame "))
    assert frame["by_kind"] == {KIND: 24, STYLE_TOPIC_KIND: 16} and frame["excluded"]["not_owner"] == 24
    totals = out.strip().splitlines()[-3].split("\t")[1:]  # the "total" row of the counts table
    assert sum(map(int, totals)) == frame["in_frame"] == 40
    assert not any(c.text in out for c in cands)


def test_a_records_file_with_no_author_is_refused():
    cands = [Candidate(c.content_hash, c.event_date, c.channel, c.relationship_class, c.style_pool, True, (), c.text, c.thread, c.order)
             for c in chat()]
    with pytest.raises(ValueError, match="no Owner-authored Record"):
        build_manifest(cands, seed=1, floor=2, total=10, min_tokens=3, last_month_complete=True)


# --- decision 2: own writing becomes style_topic items, prompted by an Owner-approved topic ---------------------------

def test_own_writing_records_become_style_topic_items_in_their_own_class():
    cands = chat(months=12, per_month=3) + posts()
    r = build_manifest(cands, seed=5, floor=4, total=24, min_tokens=3, last_month_complete=True, required=("friend", strata.OWN_WRITING))
    by_id = {c.content_hash: c for c in cands}
    topic = [it for it in r.manifest["items"] if it["kind"] == STYLE_TOPIC_KIND]
    assert topic and all(by_id[it["record_ids"][0]].channel == "linkedin_post" for it in topic)
    assert all(it["strata"] == {"relationship_class": strata.OWN_WRITING, "channel": "linkedin_post", "style_pool": strata.NO_POOL}
               for it in topic)
    assert all(by_id[it["record_ids"][0]].relationship_class == "friend" for it in r.manifest["items"] if it["kind"] == KIND)
    assert not any(p["from"][0] != p["to"][0] for p in r.manifest["pooled"])  # never pooled across classes


def test_the_topic_kind_has_its_own_fixed_prompt_and_sha_and_the_question_sha_is_unchanged():
    assert questions.PROMPT_SHA256 == "236f03cd3dfc567f22d5e42ce376d6c16630963cb3eb13bf6c07e47010a0f2f2"  # PR #90's, untouched
    k = questions.KINDS["topic"]
    assert k.sha256 == questions.TOPIC_PROMPT_SHA256 != questions.PROMPT_SHA256
    want = hashlib.sha256(json.dumps({"system": questions.TOPIC_SYSTEM, "template": questions.TOPIC_TEMPLATE, "params": questions.TOPIC_PARAMS,
                                      "replay_template": questions.TOPIC_REPLAY_TEMPLATE, "forms": questions.TOPIC_FORMS,
                                      "form_default": questions.TOPIC_FORM_DEFAULT}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert k.sha256 == want  # the replay template is pinned with the drafting prompt
    assert questions.topic_prompt("linkedin_post", "a weekend on the water.") == "Write a LinkedIn post about a weekend on the water."
    assert questions.topic_prompt("document", "x") == "Write a short note about x."
    assert k.sets == ("frozen",) and k.max_shared_run == 3 < questions.MAX_SHARED_RUN


def _topic_world(tmp_path):
    cands = posts(months=2, per_month=3)
    anchors = [questions.Anchor(c.content_hash, c.relationship_class, c.channel, c.style_pool) for c in cands]
    return cands, anchors, {c.content_hash: c for c in cands}


def test_topics_are_drafted_with_the_topic_prompt_capped_and_never_mixed_with_questions(tmp_path):
    cands, anchors, records = _topic_world(tmp_path)
    fake = FakeAnthropic(topic=lambda kw: {"topic": "time spent outdoors in winter", "usable": True})
    run = questions.draft(fake, anchors, records, tmp_path / "t.jsonl", max_cost_usd=1.0, set_name="frozen", anchors_sha256="a" * 64, kind="topic")
    assert run.drafted == len(anchors) and len(fake.of("topic")) == len(anchors) and fake.of("question") == []
    call = fake.of("topic")[0]
    assert call["system"] == questions.TOPIC_SYSTEM and call["output_config"]["format"]["schema"] == questions.TOPIC_SCHEMA
    assert cands[0].text in call["messages"][0]["content"] and cands[0].content_hash not in json.dumps(call)
    rows = questions.read_drafts(tmp_path / "t.jsonl")
    assert {r["prompt_kind"] for r in rows} == {"topic"} and {r["prompt_sha256"] for r in rows} == {questions.TOPIC_PROMPT_SHA256}
    assert {r["max_shared_run"] for r in rows} == {questions.TOPIC_MAX_SHARED_RUN}
    assert stat.S_IMODE((tmp_path / "t.jsonl").stat().st_mode) == 0o600
    with pytest.raises(questions.QuestionsError, match="another prompt kind"):  # a question run cannot resume a topic file
        questions.draft(FakeAnthropic(), anchors, records, tmp_path / "t.jsonl", max_cost_usd=1.0, set_name="frozen", anchors_sha256="a" * 64)
    with pytest.raises(questions.QuestionsError, match="--set must be one of frozen"):
        questions.draft(fake, anchors, records, tmp_path / "d.jsonl", max_cost_usd=1.0, set_name="dev", anchors_sha256="a" * 64, kind="topic")
    with pytest.raises(questions.CostCapReached):
        questions.draft(FakeAnthropic(), anchors, records, tmp_path / "cap.jsonl", max_cost_usd=0.001, set_name="frozen",
                        anchors_sha256="a" * 64, kind="topic")
    mixed = rows + [dict(rows[0], prompt_kind="question", record_id="ff" * 32)]
    with pytest.raises(questions.QuestionsError, match="mixes prompt kinds"):
        questions.review_rows(mixed, records)


def test_a_topic_that_copies_three_words_is_flagged_where_a_question_would_not_be(tmp_path):
    cands, anchors, records = _topic_world(tmp_path)
    copy = "rowing number 0"  # a three-word run of the writing ("a long reflection on rowing number 0 0")
    ov = questions.overlap(copy, cands[0].text)
    assert ov["run"] == 3
    assert questions.flagged(ov, threshold=1.1, max_run=questions.TOPIC_MAX_SHARED_RUN)
    assert not questions.flagged(ov, threshold=1.1, max_run=questions.MAX_SHARED_RUN)
    fake = FakeAnthropic(topic={"topic": copy, "usable": True})
    run = questions.draft(fake, anchors[:1], records, tmp_path / "t.jsonl", max_cost_usd=1.0, set_name="frozen", anchors_sha256="a" * 64,
                          kind="topic", threshold=1.1)
    assert run.flagged == 1


def test_topic_review_and_apply_write_the_topics_file_and_its_sha(tmp_path, capsys):
    cands, anchors, records = _topic_world(tmp_path)
    priv = tmp_path / "priv"
    src = tmp_path / "records.jsonl"
    src.write_text("".join(json.dumps({**c.__dict__, "event_date": c.event_date.isoformat(), "vault_kinds": []}) + "\n" for c in cands))
    anchors_path = tmp_path / "topic_anchors.jsonl"
    anchors_path.write_text("".join(json.dumps(a.__dict__) + "\n" for a in anchors))
    fake = FakeAnthropic(topic=lambda kw: {"topic": f"outdoor pastimes in cold weather {len(fake.calls)}", "usable": True})
    assert questions.main(["draft", "--kind", "topic", "--anchors", str(anchors_path), "--records", str(src), "--set", "frozen",
                           "--max-cost-usd", "1", "--out", str(priv / "d.jsonl")], client=fake) == 0
    assert json.loads(capsys.readouterr().out)["prompt_kind"] == "topic"
    assert questions.main(["review", "--drafts", str(priv / "d.jsonl"), "--records", str(src), "--out", str(priv / "r.csv")]) == 0
    capsys.readouterr()
    rows = list(csv.DictReader(io.StringIO((priv / "r.csv").read_text(encoding="utf-8-sig"))))
    assert tuple(rows[0]) == questions.TOPIC_REVIEW_COLUMNS and "edited_topic" in rows[0] and "edited_query" not in rows[0]
    assert "topic" in (priv / "r.csv.README.txt").read_text().casefold()
    rows[0]["decision"], rows[0]["edited_topic"] = "edit", "a cold morning on a lake"
    rows[1]["decision"] = "reject"
    for r in rows[2:]:
        r["decision"] = "approve"
    filled = tmp_path / "filled.csv"  # the Owner's own save, not written by the tool
    with filled.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=questions.TOPIC_REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    assert questions.main(["apply", "--review", str(filled), "--drafts", str(priv / "d.jsonl"), "--records", str(src),
                           "--out", str(priv / "topics.jsonl")]) == 0
    out = json.loads(capsys.readouterr().out)
    topics = [json.loads(x) for x in (priv / "topics.jsonl").read_text().splitlines()]
    assert out["out_sha256"] == hashlib.sha256((priv / "topics.jsonl").read_bytes()).hexdigest()
    assert out["prompt_sha256"] == questions.TOPIC_PROMPT_SHA256 and (out["approved"], out["edited"], out["rejected"]) == (len(rows) - 2, 1, 1)
    assert all(set(t) == {"record_id", "topic", "decision"} for t in topics) and topics[0]["topic"] == "a cold morning on a lake"
    summary = json.loads((priv / "topics.jsonl.summary.json").read_text())
    assert summary["out_sha256"] == out["out_sha256"] and summary["max_shared_run"] == questions.TOPIC_MAX_SHARED_RUN
    for p in priv.iterdir():
        assert stat.S_IMODE(p.stat().st_mode) == 0o600, p


# --- each Grantee's prompts (laadtushar/splinter#150) --------------------------------------------------------------

def _pool_world(tmp_path, grantees: dict[str, int]):
    """A records file and a roster: per rater code, one thread with `grantees[code]` Owner replies a month for twelve
    months of 2026 (the three after the latest T are October to December). Returns (records, roster, candidates)."""
    cands = []
    for n, (rid, per_month) in enumerate(grantees.items()):
        for i in range(12 * per_month):
            when = datetime(2026, 1 + i // per_month, 2, tzinfo=UTC) + timedelta(hours=i % per_month)
            for k, author in enumerate((FRIEND, "owner")):
                cands.append(cand(10_000 * n + 2 * i + k, when + timedelta(minutes=k), author=author, thread=f"thread-{rid}", order=2 * i + k))
    src, roster = tmp_path / "records.jsonl", tmp_path / "roster.jsonl"
    src.write_text("".join(json.dumps({**c.__dict__, "event_date": c.event_date.isoformat(), "vault_kinds": []}) + "\n" for c in cands))
    roster.write_text("".join(json.dumps(r) + "\n" for r in [{"rater_id": rid, "group": "grantee", "threads": [f"thread-{rid}"]} for rid in grantees]
                              + [{"rater_id": "s1", "group": "stranger", "threads": []}]))
    return src, roster, cands


def _pool_rows(out: str) -> dict[tuple[str, str], list[int]]:
    lines = out.split("prompts per Grantee")[1].splitlines()[2:]
    return {(x[0], x[1]): [int(v) for v in x[2:]] for x in (line.split("\t") for line in lines) if len(x) > 2}


def test_counts_only_reports_each_grantees_prompts_per_t_without_text_or_thread(tmp_path, capsys):
    src, roster, cands = _pool_world(tmp_path, {"g1": 4, "g2": 1})
    testset.main(["--records", str(src), "--counts-only", "--floor", "3", "--total", "30", "--last-month-complete", "--roster", str(roster)])
    out = capsys.readouterr().out
    rows = _pool_rows(out)
    assert rows[("2026-10 (D7)", "g1")][:2] == [12, 12] and rows[("2026-10 (D7)", "g2")][:2] == [3, 3]  # eligible, distinct prompts
    assert rows[("2026-02", "g1")][0] == 44  # every boundary the rule considers, back to the second month
    assert rows[("2026-10 (D7)", "g1")][2] == 12 and rows[("2026-02", "g1")][2] == 24  # expected in a sample of 30: all, then 4 of 5
    assert not any(k[1] == "s1" for k in rows)  # strangers rate Owner-written prompts
    assert not any(c.text in out or c.content_hash in out for c in cands) and "thread-" not in out


def test_consecutive_replies_count_as_items_but_as_one_prompt():
    t0 = datetime(2026, 3, 1, tzinfo=UTC)
    cands = [cand(n, t0 + timedelta(minutes=n), author=FRIEND if n == 0 else "owner", order=n) for n in range(3)]
    frame = style_frame(cands, min_tokens=3)
    row, = testset.grantee_pools(cands, frame, [{"rater_id": "g1", "group": "grantee", "threads": ["t1"]}], ["2026-03"], total=10, floor=1)
    assert (row["eligible"], row["distinct_prompts"]) == (2, 1)


def _freeze(tmp_path, src, roster, total, name="m.json"):
    out = tmp_path / name
    testset.main(["--records", str(src), "--out", str(out), "--seed", "1", "--total", str(total), "--floor", "3", "--last-month-complete", "--roster", str(roster)])
    return json.loads(out.read_text())


def test_top_ups_draw_until_240_showable_prompts_and_the_report_counts_the_rest(tmp_path, capsys):
    src, roster, _ = _pool_world(tmp_path, {"g1": 100})  # 300 prompts after T
    lines = [json.loads(x) for x in src.read_text().splitlines()]
    hidden = 0
    for n, r in enumerate(lines):
        if r["author"] == "owner" and r["event_date"] >= "2026-10" and hidden < 40:
            if hidden % 2:
                r["text"] += " <phone>"
            else:
                lines[n - 1]["text"] += " Person-abcdefgh"  # the message it answers
            hidden += 1
    src.write_text("".join(json.dumps(r) + "\n" for r in lines))
    m = _freeze(tmp_path, src, roster, 100)
    eligible, distinct, sampled, top_up, rated, left = _pool_rows(capsys.readouterr().out.split("allocation")[0])[("2026-10", "g1")]
    assert (eligible, distinct, rated, left) == (260, 260, 240, 40) and sampled + top_up == 240
    records = {r["content_hash"]: r for r in lines}
    top = {i for it in m["items"] if it.get("top_up") for i in it["record_ids"]}
    assert not any("<phone>" in records[i]["text"] for i in top)
    sample = [it for it in m["items"] if not it.get("top_up")]  # a sample item that cannot be shown stays in the sample
    assert sample == build_manifest(testset.load_candidates(src), seed=1, floor=3, total=100, last_month_complete=True).manifest["items"]


def test_the_freeze_adds_top_ups_after_an_unchanged_sample_and_reports_the_allocation(tmp_path, capsys):
    src, roster, cands = _pool_world(tmp_path, {"g1": 100, "g2": 20})  # 300 and 60 prompts after T
    m = _freeze(tmp_path, src, roster, 100)
    out = capsys.readouterr().out
    plain = build_manifest(testset.load_candidates(src), seed=1, floor=3, total=100, last_month_complete=True).manifest
    sample = [it for it in m["items"] if not it.get("top_up")]
    assert m["items"][: len(sample)] == sample == plain["items"]  # the stratified sample, byte for byte, before every top-up
    top = m["items"][len(sample):]
    assert m["rating_top_up"] == {"items": len(top)} and all(it["top_up"] and it["kind"] == KIND and it["context_ids"] for it in top)
    rows = _pool_rows(out.split("allocation")[0])
    (e1, d1, s1, t1, r1, h1), (e2, d2, s2, t2, r2, h2) = rows[("2026-10", "g1")], rows[("2026-10", "g2")]
    assert h1 == h2 == 0 and (e1, d1, t1, r1) == (300, 300, 240 - s1, 240) and (e2, d2, t2, r2) == (60, 60, 60 - s2, 60) and s1 + s2 == 100
    assert "allocation g1: A0 50 A3 50 A1 30 A2 30 A3o 30 A0o 30 H4 20" in out and "allocation g2: A0 30 A3 30 A1 0" in out
    assert f"rating top-ups {len(top)}" in out and "thread-" not in out and not any(c.text in out or c.content_hash in out for c in cands[:200])
    assert _freeze(tmp_path, src, roster, 100, "again.json") == m  # seeded

    frozen = testset.FrozenTestSet.load(tmp_path / "m.json")
    ids = {i for it in top for i in it["record_ids"]}
    assert frozen.top_up_ids == ids and ids <= frozen.ids  # the guard hides a top-up like any test item
    assert all(frozen.blocks(i) for it in top for i in [*it["record_ids"], *it["context_ids"]])


def test_top_ups_stay_out_of_everything_defined_on_the_sample(tmp_path, capsys):
    from splinter.eval import frozen_qa, must_abstain, rating_trials as rt, s9_grader

    src, roster, _ = _pool_world(tmp_path, {"g1": 100})
    m = _freeze(tmp_path, src, roster, 100)
    records = [json.loads(x) for x in src.read_text().splitlines()]
    top = {i for it in m["items"] if it.get("top_up") for i in it["record_ids"]}
    sample = {i for it in m["items"] if not it.get("top_up") for i in it["record_ids"]}
    assert len(top) == 140 and set(frozen_qa.manifest_test_records(m)) == sample == set(must_abstain.frozen_items_context(m))
    items, _ = rp.build_items(m, records)
    assert {i for it in items for i in it["record_ids"]} == sample
    everything, _ = rp.build_items(m, records, top_ups=True)
    assert everything[: len(items)] == items and len(everything) == 240
    lines = [json.dumps(i) for i in everything]
    loaded = rp.load_items("\n".join(lines).encode(), testset.FrozenTestSet.load(tmp_path / "m.json"))
    assert [i.top_up for i in loaded] == [False] * 100 + [True] * 140
    graded, left = s9_grader.select([{"item_id": "a"}, {"item_id": "b", "top_up": True}])
    assert [r["item_id"] for r in graded] == ["a"] and left["top_up"] == 1

    # the assignment: every prompt once, A0o and A1 answer all of theirs, the others only their top-ups
    style = rt.style_items(m, records)
    rows = rt.assign(style, rt.load_roster(roster.read_bytes()), seed=m["seed"])
    assert Counter(r["arm"] for r in rows) == {a: k for a, k in rt.allocation(240).items() if k} and len({r["item_id"] for r in rows}) == 240
    files = rt.arm_items(rows, style)
    for arm, got in files.items():
        mine = {r["item_id"] for r in rows if r["arm"] == arm or (r["arm"] == "H4" and arm in ("A3", "A2"))}
        want = mine if arm in ("A0o", "A1") else {r["item_id"] for r in rows if r["item_id"] in mine and r["top_up"]}
        assert {i["item_id"] for i in got} == want and len(got) == len(want)
    assert set(files) == set(rt.STYLE_ARMS)


def test_the_freeze_refuses_a_grantee_whose_threads_hold_nothing(tmp_path, capsys):
    src, roster, _ = _pool_world(tmp_path, {"g1": 4})
    roster.write_text(roster.read_text() + json.dumps({"rater_id": "g9", "group": "grantee", "threads": ["thread-typo"]}) + "\n")
    with pytest.raises(SystemExit) as e:
        testset.main(["--records", str(src), "--out", str(tmp_path / "m.json"), "--seed", "1", "--last-month-complete", "--roster", str(roster)])
    err = capsys.readouterr().err
    assert e.value.code == 2 and "g9" in err and "g1" not in err and "thread-" not in err and not (tmp_path / "m.json").exists()


def test_the_freeze_needs_the_roster(tmp_path, capsys):
    src, _, _ = _pool_world(tmp_path, {"g1": 4})
    with pytest.raises(SystemExit) as e:
        testset.main(["--records", str(src), "--out", str(tmp_path / "m.json"), "--seed", "1"])
    assert e.value.code == 2 and "--roster" in capsys.readouterr().err and not (tmp_path / "m.json").exists()


def _manifest_with_topics(tmp_path):
    cands = chat(months=6, per_month=2) + posts(months=6, per_month=2)
    r = build_manifest(cands, seed=2, floor=2, total=12, min_tokens=3, last_month_complete=True)
    path = tmp_path / "m.json"
    path.write_bytes(canonical_bytes(r.manifest))
    rows = tmp_path / "records.jsonl"
    rows.write_text("".join(json.dumps({**c.__dict__, "event_date": c.event_date.isoformat(), "vault_kinds": []}) + "\n" for c in cands))
    return cands, r.manifest, path, r.sha256, rows


def test_topic_anchors_are_every_style_topic_item_of_the_verified_manifest(tmp_path, capsys):
    _, m, path, sha, _ = _manifest_with_topics(tmp_path)
    out = tmp_path / "priv" / "ta.jsonl"
    assert questions.main(["topic-anchors", "--manifest", str(path), "--expect-sha256", sha, "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    anchors = [json.loads(x) for x in out.read_text().splitlines()]
    topic_ids = {it["record_ids"][0] for it in m["items"] if it["kind"] == STYLE_TOPIC_KIND}
    assert {a["record_id"] for a in anchors} == topic_ids and printed["anchors"] == len(topic_ids) > 0
    assert printed["frozen_manifest_sha256"] == sha and stat.S_IMODE(out.stat().st_mode) == 0o600
    assert all(set(a) == {"record_id", "relationship_class", "channel", "style_pool"} for a in anchors)
    assert questions.main(["topic-anchors", "--manifest", str(path), "--expect-sha256", sha, "--out", str(out)]) == 2  # never overwrites
    assert questions.main(["topic-anchors", "--manifest", str(path), "--expect-sha256", "0" * 64, "--out", str(tmp_path / "x")]) == 2
    assert questions.main(["topic-anchors", "--manifest", str(path), "--expect-sha256", sha, "--out", str(REPO / "core" / "ta.jsonl")]) == 2
    assert not (REPO / "core" / "ta.jsonl").exists() and not (tmp_path / "x").exists()


def test_replay_items_prompts_a_style_topic_item_from_its_approved_topic(tmp_path, capsys):
    cands, m, path, sha, rows = _manifest_with_topics(tmp_path)
    by_id = {c.content_hash: c for c in cands}
    topic_ids = sorted(it["record_ids"][0] for it in m["items"] if it["kind"] == STYLE_TOPIC_KIND)
    approved = {rid: f"subject {n}" for n, rid in enumerate(topic_ids[1:])}  # the first was rejected by the Owner
    built, skipped = rp.build_items(m, [json.loads(x) for x in rows.read_text().splitlines()], approved)
    topic_built = [b for b in built if b["kind"] == STYLE_TOPIC_KIND]
    assert skipped["no_topic"] == 1 and skipped["no_prompt"] == 0 and len(topic_built) == len(approved)
    for b in topic_built:
        rid = b["record_ids"][0]
        assert b["prompt_message"] == f"Write a LinkedIn post about {approved[rid]}." and b["as_of"] == by_id[rid].event_date.isoformat()
    assert all(by_id[b["record_ids"][0]].author == "owner" for b in built)
    topics = tmp_path / "priv" / "topics.jsonl"
    topics.parent.mkdir()
    topics.write_text("".join(json.dumps({"record_id": k, "topic": v, "decision": "approved"}) + "\n" for k, v in approved.items()))
    tsha = hashlib.sha256(topics.read_bytes()).hexdigest()
    base = ["items", "--manifest", str(path), "--expect-sha256", sha, "--records", str(rows)]
    assert rp.main([*base, "--topics", str(topics), "--expect-topics-sha256", tsha, "--out", str(tmp_path / "priv" / "i.jsonl")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["by_kind"][STYLE_TOPIC_KIND] == len(approved) and out["skipped"]["no_topic"] == 1
    items = rp.load_items(tmp_path / "priv" / "i.jsonl", testset.FrozenTestSet.load(path))
    assert {i.kind for i in items} == {KIND, STYLE_TOPIC_KIND}
    assert rp.main([*base, "--out", str(tmp_path / "priv" / "j.jsonl")]) == 2  # style_topic items need the topics file
    assert "--topics" in capsys.readouterr().err
    assert rp.main([*base, "--topics", str(topics), "--out", str(tmp_path / "priv" / "k.jsonl")]) == 2  # and its published sha256
    assert rp.main([*base, "--topics", str(topics), "--expect-topics-sha256", "f" * 64, "--out", str(tmp_path / "priv" / "l.jsonl")]) == 2
    assert not any((tmp_path / "priv" / n).exists() for n in ("j.jsonl", "k.jsonl", "l.jsonl"))


def test_the_freeze_addendum_template_names_the_topic_prompt_and_the_topics_file():
    text = (REPO / "docs" / "research" / "freeze-addendum-template.md").read_text(encoding="utf-8")
    assert questions.TOPIC_PROMPT_SHA256 in text and questions.PROMPT_SHA256 in text
    low = text.casefold()
    for needle in ("topics file sha256", "style_topic", "style_pairwise", "topic prompt sha256", "amendment 1f"):
        assert needle in low, needle


# --- decision 3: the style-pool stratum comes from the channel, by the live Twin's grouping --------------------------

def test_the_pool_rule_is_the_live_twins_channel_grouping():
    for group, kinds in stylepool.CHANNEL_KINDS.items():
        for kind in kinds:
            assert strata.style_pool_of(kind) == group
    assert strata.style_pool_of("whatsapp") == strata.style_pool_of("instagram") == stylepool.CASUAL
    assert strata.style_pool_of("gmail_message") == strata.style_pool_of("linkedin_message") == stylepool.PROFESSIONAL
    for kind in (*strata.OWN_WRITING_KINDS, "a_future_kind"):
        assert strata.style_pool_of(kind) == strata.NO_POOL
    pooled = {k for kinds in stylepool.CHANNEL_KINDS.values() for k in kinds}
    assert not pooled & set(strata.OWN_WRITING_KINDS)  # own writing never enters a live pool
    source = Path(strata.__file__).read_text(encoding="utf-8")
    assert '"whatsapp"' not in source and '"gmail_message"' not in source  # imported, not copied


def test_freeze_input_derives_the_pool_from_the_channel_and_marks_own_writing():
    t = "2026-03-01T10:00:00+00:00"

    def row(n, kind, author, thread):
        return {"content_hash": f"{n:064x}", "event_date": t, "source_kind": kind, "author": author, "thread": thread,
                "text": f"words {n} here", "quotable": True}

    rows = [row(1, "whatsapp", FRIEND, FRIEND), row(2, "whatsapp", "owner", FRIEND), row(3, "gmail_message", "owner", OTHER),
            row(4, "linkedin_post", "owner", "post-1"), row(5, "document", "owner", "notes.txt"), row(6, "linkedin_comment", "owner", "post-x"),
            row(7, "instagram", "owner", "group-without-class")]
    cands, corpus, counts = freeze_input.convert(rows, {FRIEND: "friend", OTHER: "work"})
    got = {c["content_hash"][-1]: (c["relationship_class"], c["style_pool"], c["author"]) for c in cands}
    assert got == {"1": ("friend", "casual_chat", FRIEND), "2": ("friend", "casual_chat", "owner"), "3": ("work", "professional", "owner"),
                   "4": ("own_writing", "no_pool", "owner"), "5": ("own_writing", "no_pool", "owner"),
                   "6": ("own_writing", "no_pool", "owner"), "7": ("unclassified", "casual_chat", "owner")}
    assert counts["own_writing"] == 3 and counts["unclassified"] == 1 and counts["owner_authored"] == 6
    assert counts["by_style_pool"] == {"casual_chat": 3, "no_pool": 3, "professional": 1}
    assert "style_pool" not in counts  # no constant any more


def test_freeze_input_classes_the_owners_replies_by_the_other_people_of_the_thread():
    """The importer's thread label is a Pseudonym of the thread, so it is in no class of the config."""
    def row(n, author, thread):
        return {"content_hash": f"{n:064x}", "event_date": "2026-03-01T10:00:00+00:00", "source_kind": "whatsapp", "author": author,
                "thread": thread, "text": f"words {n} here", "quotable": True}

    threads = {"one-friend": [FRIEND], "two-classes": [FRIEND, OTHER], "partly-unknown": [FRIEND, "Person-zzzzzzzz"],
               "unknown": ["Person-zzzzzzzz"], "no-reply": [], "Thread-named": [FRIEND, OTHER]}
    rows = [row(10 * t + n, a, name) for t, (name, others) in enumerate(threads.items(), start=1) for n, a in enumerate(["owner", *others])]
    cands, _, counts = freeze_input.convert(rows, {FRIEND: "friend", OTHER: "work", "Thread-named": "group"})
    own = {c["thread"]: c["relationship_class"] for c in cands if c["author"] == "owner"}
    assert own == {"one-friend": "friend", "two-classes": "unclassified", "partly-unknown": "unclassified", "unknown": "unclassified",
                   "no-reply": "unclassified", "Thread-named": "group"}
    others = {(c["thread"], c["author"]): c["relationship_class"] for c in cands if c["author"] != "owner"}
    assert others[("two-classes", FRIEND)] == "friend" and others[("two-classes", OTHER)] == "work"  # a person keeps their own class
    assert counts["unclassified"] == 4 + 2


def test_freeze_input_has_no_style_pool_flag(capsys):
    with pytest.raises(SystemExit) as e:  # the constant is gone: the pool is the channel's, by rule
        freeze_input.main(["--records", "x", "--owner-id", "y", "--candidates-out", "a", "--corpus-out", "b", "--style-pool", "own"])
    assert e.value.code == 2 and "--style-pool" in capsys.readouterr().err


def test_the_strata_module_imports_no_database_driver():
    code = "import sys, splinter.eval.strata, splinter.eval.testset; print(any(m.split('.')[0] == 'psycopg' for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": str(Path(strata.__file__).resolve().parents[2]), "PATH": ""})
    assert out.stdout.strip() == "False"


def test_manifest_hash_is_still_canonical_with_kinds(tmp_path):
    _, m, path, sha, _ = _manifest_with_topics(tmp_path)
    assert manifest_hash(m) == sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert {it["kind"] for it in m["items"]} == {KIND, STYLE_TOPIC_KIND}
