"""Memory-QA questions (`eval.questions`) and frozen memory-QA anchors (`eval.frozen_qa`): Claude drafts, the Owner
decides, one tool for both sets. Synthetic data only; every model call goes to `FakeAnthropic`, never the network."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

import devset_fixtures as w
from splinter.eval import devset, frozen_qa, questions
from splinter.eval.frozen import FreezeError, load_verified
from splinter.eval.retrieval_select import frozen_items
from splinter.eval.testset import Candidate, canonical_bytes, exchange_context, manifest_hash, manifest_item
from twin_ask_fixtures import FakeAnthropic
from file_modes import owner_only

REPO = Path(questions.__file__).resolve().parents[4]
PSEUDO = "Person-abcdefgh"  # the Pseudonymiser's shape: prefix and 8 base32 characters (invented)
RAW_NAME = "Wilhelmina Quaxley"  # an invented "real" name that must never reach a prompt


def style_manifest(cands: list[Candidate]) -> dict:
    """A frozen manifest as the freeze builder writes it: style items only, one per post-T Record of threads f*."""
    ctx = exchange_context(cands)
    items = [manifest_item("style_pairwise", (c.relationship_class, c.channel, c.style_pool), [c.content_hash],
                           ctx.get(c.content_hash, []), arm_seed=1) for c in cands if c.thread.startswith("f")]
    return {"version": 2, "t": w.T, "seed": 1, "floor": 5, "min_tokens": 3, "items": items}


@pytest.fixture()
def world(tmp_path):
    cands = w.candidates()
    fm = style_manifest(cands)
    fpath, fsha = w.write_frozen(tmp_path, fm)
    return cands, fpath, fsha, w.write_records(tmp_path, cands)


def _anchors(tmp_path, cands, n=4) -> Path:
    p = tmp_path / "anchors.jsonl"
    p.write_text("".join(json.dumps({"record_id": c.content_hash, "relationship_class": c.relationship_class, "channel": c.channel,
                                     "style_pool": c.style_pool}) + "\n" for c in cands[:n]), encoding="utf-8")
    return p


def _draft(tmp_path, cands, client, *, n=4, cap=1.0, out="drafts.jsonl", **kw):
    anchors = [questions.Anchor(c.content_hash, c.relationship_class, c.channel, c.style_pool) for c in cands[:n]]
    return questions.draft(client, anchors, {c.content_hash: c for c in cands}, tmp_path / out,
                           max_cost_usd=cap, set_name="dev", anchors_sha256="a" * 64, **kw)


def _review(rows: list[dict]) -> list[dict]:
    return [{"record_id": r["record_id"], "decision": r.get("decision", ""), "edited_query": r.get("edited_query", ""), "said_before": r.get("said_before", "")}
            for r in rows]


# --- the cost cap fails closed ---------------------------------------------------------------------------------

def test_the_cost_cap_stops_before_any_call_that_could_pass_it(tmp_path, world):
    cands = world[0]
    fake = FakeAnthropic()
    with pytest.raises(questions.CostCapReached):
        _draft(tmp_path, cands, fake, cap=0.001)  # below one call's worst case
    assert fake.of("question") == []
    assert questions.read_drafts(tmp_path / "drafts.jsonl") == []


def test_the_cap_counts_spend_already_in_the_file_and_never_passes_it(tmp_path, world):
    cands = world[0]
    prompt = questions.render(cands[0].text, cands[0].channel)
    worst = questions.worst_case_cost(prompt)
    fake = FakeAnthropic()
    cap = 2 * worst + 1e-9  # room for two worst-case calls; actual calls cost far less, so the cap is not reached
    run = _draft(tmp_path, cands, fake, n=2, cap=cap)
    assert run.drafted == 2 and run.spent_usd <= cap
    # a resumed run over more anchors starts from the recorded spend: the third call's worst case no longer fits
    fake2 = FakeAnthropic()
    with pytest.raises(questions.CostCapReached):
        _draft(tmp_path, cands, fake2, n=4, cap=run.spent_usd + worst * 0.5)
    assert fake2.of("question") == []  # the two done anchors were skipped, the next one refused


def test_the_cli_exits_3_at_the_cap_and_refuses_an_unpriced_or_missing_cap(tmp_path, world, capsys):
    cands, _, _, records = world
    anchors = _anchors(tmp_path, cands)
    base = ["draft", "--anchors", str(anchors), "--records", str(records), "--set", "dev", "--out", str(tmp_path / "d.jsonl")]
    fake = FakeAnthropic()
    assert questions.main([*base, "--max-cost-usd", "0.0001"], client=fake) == 3
    assert fake.of("question") == []
    assert questions.main([*base, "--max-cost-usd", "0"], client=fake) == 2
    with pytest.raises(questions.QuestionsError, match="no price"):
        questions.draft(fake, questions.load_anchors(anchors), {}, tmp_path / "x.jsonl", max_cost_usd=1, set_name="dev",
                        anchors_sha256="0" * 64, model="claude-unpriced")


# --- output stays outside the repo, mode 600 -------------------------------------------------------------------

def test_every_output_is_refused_inside_the_repo(tmp_path, world):
    cands, fpath, fsha, records = world
    anchors = _anchors(tmp_path, cands)
    inside = REPO / "qa-out"
    fake = FakeAnthropic()
    assert questions.main(["draft", "--anchors", str(anchors), "--records", str(records), "--set", "dev", "--max-cost-usd", "1",
                           "--out", str(inside / "d.jsonl")], client=fake) == 2
    _draft(tmp_path, cands, fake)
    assert questions.main(["review", "--drafts", str(tmp_path / "drafts.jsonl"), "--records", str(records),
                           "--out", str(inside / "r.csv")]) == 2
    rev = tmp_path / "r.csv"
    rev.write_text("record_id,decision,edited_query\n", encoding="utf-8")
    assert questions.main(["apply", "--review", str(rev), "--drafts", str(tmp_path / "drafts.jsonl"), "--out", str(inside / "q.jsonl")]) == 2
    assert frozen_qa.main(["anchors", "--records", str(records), "--manifest", str(fpath), "--expect-sha256", fsha, "--seed", "3",
                           "--out", str(inside / "a.jsonl")]) == 2
    assert not inside.exists() and fake.of("question") != []


def test_outputs_are_mode_600_and_never_overwritten(tmp_path, world):
    cands, _, _, records = world
    _draft(tmp_path, cands, FakeAnthropic())
    out = tmp_path / "review.csv"
    assert questions.main(["review", "--drafts", str(tmp_path / "drafts.jsonl"), "--records", str(records), "--out", str(out)]) == 0
    guide = tmp_path / "review.csv.README.txt"
    for p in (tmp_path / "drafts.jsonl", out, guide):
        assert owner_only(p)
    assert "Person-xxxxxxxx" in guide.read_text() and "edited_query" in guide.read_text()
    assert questions.main(["review", "--drafts", str(tmp_path / "drafts.jsonl"), "--records", str(records), "--out", str(out)]) == 2


# --- only pseudonymised text reaches the model ----------------------------------------------------------------

def test_only_the_records_pseudonymised_text_reaches_the_prompt(tmp_path):
    when = datetime(2026, 3, 2, 9)
    secret_thread = f"chat with {RAW_NAME}"
    cands = [Candidate(w.rid(f"p{i}"), when + timedelta(days=i), "whatsapp", "friend", "own", True, (),
                       f"{PSEUDO} said the pottery class moves to tuesday evenings number {i}", secret_thread, i) for i in range(3)]
    records = tmp_path / "records.jsonl"
    rows = []
    for c in cands:  # the export carries fields beside text; none of them may reach the model
        rows.append({"content_hash": c.content_hash, "event_date": c.event_date.isoformat(), "channel": c.channel,
                     "relationship_class": c.relationship_class, "style_pool": c.style_pool, "quotable": True, "vault_kinds": [],
                     "text": c.text, "thread": c.thread, "order": c.order, "author": RAW_NAME, "raw_text": c.text.replace(PSEUDO, RAW_NAME)})
    records.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    anchors = _anchors(tmp_path, cands, 3)
    fake = FakeAnthropic()
    # the dev set: its anchors may be anyone's, while a frozen-set Record that is not the Owner's is never sent (Amendment 2c)
    assert questions.main(["draft", "--anchors", str(anchors), "--records", str(records), "--set", "dev", "--max-cost-usd", "1",
                           "--out", str(tmp_path / "d.jsonl")], client=fake) == 0
    calls = fake.of("question")
    assert len(calls) == 3
    for call, c in zip(calls, cands, strict=True):
        sent = json.dumps({k: call[k] for k in ("system", "messages")})
        assert c.text in call["messages"][0]["content"] and PSEUDO in sent
        assert RAW_NAME not in sent and "Quaxley" not in sent and c.content_hash not in sent
        assert call["model"] == questions.MODEL and "temperature" not in call and "top_p" not in call
    assert all(c.text not in call["system"] for call in calls for c in cands)  # the system prompt is fixed


def test_a_record_holding_a_denylisted_name_is_never_sent(tmp_path, world):
    cands = list(world[0][:3])
    leaky = Candidate(w.rid("leaky"), datetime(2026, 2, 2), "whatsapp", "friend", "own", True, (),
                      f"lunch with {RAW_NAME.upper()} on friday at noon", "solo", 0)
    names = tmp_path / "names.txt"
    names.write_text(f"# private\n{RAW_NAME}\n", encoding="utf-8")
    fake = FakeAnthropic()
    run = _draft(tmp_path, [leaky, *cands], fake, n=4, names=questions.load_names(names))
    assert run.denylisted == 1 and len(fake.of("question")) == 3
    assert all("lunch with" not in c["messages"][0]["content"] for c in fake.of("question"))


# --- overlap ---------------------------------------------------------------------------------------------------

def test_high_overlap_drafts_are_flagged_and_paraphrases_are_not(tmp_path):
    text = f"{PSEUDO} booked the ferry to the island for the second weekend of august"
    c = Candidate(w.rid("ov"), datetime(2026, 3, 1), "whatsapp", "friend", "own", True, (), text, "t", 0)
    copy = "When was the ferry to the island booked for the second weekend of august?"
    para = f"Which boat trip did {PSEUDO} arrange for late summer?"
    assert questions.flagged(questions.overlap(copy, text), threshold=0.5, max_run=4)
    ov = questions.overlap(para, text)
    assert ov["run"] < 4 and ov["share"] < 0.5 and not questions.flagged(ov, threshold=0.5, max_run=4)
    assert questions.overlap(f"what did {PSEUDO} say", text)["share"] == 0.0  # naming the person is not overlap
    script = iter([{"question": copy, "answerable": True}, {"question": para, "answerable": True}])
    fake = FakeAnthropic(question=lambda kw: next(script))
    c2 = Candidate(w.rid("ov2"), datetime(2026, 3, 2), "whatsapp", "friend", "own", True, (), text, "t", 1)
    run = _draft(tmp_path, [c, c2], fake, n=2)
    assert [r["flag"] for r in run.rows] == [True, False] and run.flagged == 1
    rows = questions.review_rows(run.rows, {c.content_hash: c, c2.content_hash: c2})
    assert rows[0]["flag"] == "high overlap" and rows[0]["record_id"] == c.content_hash  # flagged rows come first


def test_failed_refused_and_unanswerable_drafts_are_recorded_not_kept(tmp_path, world):
    cands = world[0]

    def boom(kw):
        raise RuntimeError(f"upstream echoed {kw['messages'][0]['content'][:20]}")

    answers = iter([{"question": "", "answerable": False}, "not json", boom])
    fake = FakeAnthropic(question=lambda kw: (lambda a: a(kw) if callable(a) else a)(next(answers)))
    run = _draft(tmp_path, cands, fake, n=3)
    assert [r["status"] for r in run.rows] == ["no_question", "invalid", "error:RuntimeError"]
    assert all(r["draft"] == "" for r in run.rows)
    assert "upstream echoed" not in (tmp_path / "drafts.jsonl").read_text()
    run2 = _draft(tmp_path, cands, FakeAnthropic(), n=3)  # resumes: the two failures are retried, the no-question kept
    assert run2.skipped_done == 1 and run2.drafted == 2


def test_each_draft_records_prompt_sha_model_usage_and_cost(tmp_path, world):
    run = _draft(tmp_path, world[0], FakeAnthropic(question_usage=dict(input_tokens=500, cache_read_input_tokens=0,
                                                                       cache_creation_input_tokens=0, output_tokens=100)), n=1)
    r = run.rows[0]
    assert r["prompt_sha256"] == questions.PROMPT_SHA256 and len(r["prompt_sha256"]) == 64
    assert r["model"] == r["served_model"] == "claude-sonnet-5-5"
    assert r["usage"]["input_tokens"] == 500 and r["cost_usd"] == pytest.approx(500 * 2 / 1e6 + 100 * 10 / 1e6)
    with pytest.raises(questions.QuestionsError, match="another prompt"):
        questions.draft(FakeAnthropic(), [], {}, tmp_path / "drafts.jsonl", max_cost_usd=1, set_name="frozen",
                        anchors_sha256=r["anchors_sha256"])


# --- apply -----------------------------------------------------------------------------------------------------

def _drafts_for(cands, n):
    return [{"record_id": c.content_hash, "status": "ok", "draft": f"draft question {i}", "set": "dev", "cost_usd": 0.001}
            for i, c in enumerate(cands[:n])]


def test_apply_drops_rejected_unreviewed_and_invalid_rows_and_counts_them(world):
    cands = world[0]
    drafts = _drafts_for(cands, 7)
    review = _review([
        {"record_id": cands[0].content_hash, "decision": "approve"},
        {"record_id": cands[1].content_hash, "decision": "Reject"},
        {"record_id": cands[2].content_hash, "decision": ""},
        {"record_id": cands[3].content_hash, "decision": "maybe"},
        {"record_id": cands[4].content_hash, "decision": "edit"},  # edit with no text
        {"record_id": cands[5].content_hash, "decision": "y"},
        {"record_id": "f" * 64, "decision": "approve"},  # never drafted
    ])
    a = questions.apply_review(review, drafts)
    assert [q["record_id"] for q in a.queries] == [cands[0].content_hash, cands[5].content_hash]
    assert a.counts == {"approved": 2, "edited": 0, "rejected": 1, "unreviewed": 1, "invalid": 3, "denylisted": 0}
    assert a.summary["queries"] == 2 and a.summary["share_edited"] == 0.0 and a.summary["drafting_cost_usd"] == pytest.approx(0.007)
    with pytest.raises(questions.QuestionsError, match="second row"):
        questions.apply_review(review + review[:1], drafts)


def test_a_question_marked_as_answered_earlier_too_says_so_and_nothing_else_does(world, tmp_path):
    cands = world[0]
    drafts = _drafts_for(cands, 3)
    a = questions.apply_review(_review([{"record_id": c.content_hash, "decision": "approve", "said_before": s}
                                        for c, s in zip(cands, ("Yes", "", "no"))]), drafts)
    assert [q.get("said_before") for q in a.queries] == [True, None, None] and a.summary["said_before"] == 1
    path = tmp_path / "q.jsonl"
    path.write_text("".join(json.dumps(q) + "\n" for q in a.queries), encoding="utf-8")
    assert devset.load_said_before(path) == {cands[0].content_hash} and len(devset.load_queries(path)) == 3
    with pytest.raises(questions.QuestionsError, match="line 2: said_before"):
        questions.apply_review(_review([{"record_id": cands[0].content_hash, "decision": "approve", "said_before": "maybe"}]), drafts)


def test_the_owners_edited_text_wins_over_the_draft(world):
    cands = world[0]
    drafts = _drafts_for(cands, 4)
    review = _review([
        {"record_id": cands[0].content_hash, "decision": "edit", "edited_query": "  my own wording  "},
        {"record_id": cands[1].content_hash, "decision": "approve", "edited_query": "approved but reworded"},
        {"record_id": cands[2].content_hash, "decision": "approve", "edited_query": "draft question 2"},  # same as the draft
        {"record_id": cands[3].content_hash, "decision": "reject", "edited_query": "rejected wording"},
    ])
    a = questions.apply_review(review, drafts)
    assert a.queries == [
        {"record_id": cands[0].content_hash, "query": "my own wording", "decision": "edited"},
        {"record_id": cands[1].content_hash, "query": "approved but reworded", "decision": "edited"},
        {"record_id": cands[2].content_hash, "query": "draft question 2", "decision": "approved"},
    ]
    assert a.counts["edited"] == 2 and a.counts["approved"] == 1 and a.counts["rejected"] == 1
    assert a.summary["share_edited"] == pytest.approx(2 / 3, abs=1e-4)


def test_a_question_with_no_draft_needs_the_owners_own_text(world):
    cands = world[0]
    drafts = [{"record_id": cands[0].content_hash, "status": "no_question", "draft": ""},
              {"record_id": cands[1].content_hash, "status": "no_question", "draft": ""}]
    a = questions.apply_review(_review([{"record_id": cands[0].content_hash, "decision": "approve"},
                                        {"record_id": cands[1].content_hash, "decision": "edit", "edited_query": "written by the owner"}]), drafts)
    assert a.counts["invalid"] == 1 and a.queries == [{"record_id": cands[1].content_hash, "query": "written by the owner", "decision": "edited"}]


def test_a_query_holding_a_denylisted_name_is_dropped(world):
    cands = world[0]
    a = questions.apply_review(_review([{"record_id": cands[0].content_hash, "decision": "edit",
                                         "edited_query": f"what did {RAW_NAME} cook"}]), _drafts_for(cands, 1),
                               names=[questions.fold(RAW_NAME)])
    assert a.counts["denylisted"] == 1 and a.queries == []


def test_draft_review_apply_round_trip_through_the_cli_feeds_devset_build(tmp_path, world, capsys):
    cands, fpath, fsha, records = world
    anchors = tmp_path / "dev_anchors.jsonl"
    base = ["--records", str(records), "--manifest", str(fpath), "--expect-sha256", fsha, "--seed", "5", "--size", "20"]
    assert devset.main(["anchors", *base, "--out", str(anchors)]) == 0
    fake = FakeAnthropic(question=lambda kw: {"question": f"what was settled in message {len(fake.calls)}", "answerable": True})
    drafts = tmp_path / "dev_drafts.jsonl"
    assert questions.main(["draft", "--anchors", str(anchors), "--records", str(records), "--set", "dev", "--max-cost-usd", "2",
                           "--out", str(drafts)], client=fake) == 0
    review = tmp_path / "dev_review.csv"
    assert questions.main(["review", "--drafts", str(drafts), "--records", str(records), "--out", str(review)]) == 0
    rows = list(csv.DictReader(io.StringIO(review.read_text(encoding="utf-8-sig"))))
    assert tuple(rows[0]) == questions.QUESTION_REVIEW_COLUMNS and all(r["record_text"] for r in rows)
    rows[0]["decision"], rows[1]["decision"], rows[1]["edited_query"], rows[2]["decision"] = "approve", "edit", "my wording", "reject"
    filled = tmp_path / "dev_review_filled.csv"
    with filled.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=questions.QUESTION_REVIEW_COLUMNS)
        wr.writeheader()
        wr.writerows(rows)
    queries = tmp_path / "dev_queries.jsonl"
    capsys.readouterr()
    assert questions.main(["apply", "--review", str(filled), "--drafts", str(drafts), "--records", str(records), "--out", str(queries)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["approved"], summary["edited"], summary["rejected"]) == (1, 1, 1) and summary["unreviewed"] == len(rows) - 3
    assert json.loads((tmp_path / "dev_queries.jsonl.summary.json").read_text())["share_edited"] == 0.5
    assert owner_only(queries)
    assert len(devset.load_queries(queries)) == 2
    assert devset.main(["build", *base, "--queries", str(queries), "--out", str(tmp_path / "dev.json")]) == 0
    m = json.loads((tmp_path / "dev.json").read_text())
    assert len(m["items"]) == 2 and m["no_query"] == len(rows) - 2


# --- frozen memory-QA anchors -----------------------------------------------------------------------------------

def test_frozen_anchors_are_test_items_of_the_unchanged_manifest(world):
    cands, fpath, fsha, records = world
    before = fpath.read_bytes()
    freeze = load_verified(fpath, fsha)
    s = frozen_qa.sample_anchors(cands, freeze, seed=3, size=30)
    ids = [rid for _, rid in s.anchors()]
    assert ids and all(freeze.frozen.contains(r) for r in ids)
    assert fpath.read_bytes() == before and manifest_hash(json.loads(before)) == fsha
    assert s.picked == frozen_qa.sample_anchors(list(reversed(cands)), freeze, seed=3, size=30).picked  # seeded, order-free
    assert s.picked != frozen_qa.sample_anchors(cands, freeze, seed=4, size=30).picked


def test_frozen_anchors_refuse_a_records_file_without_every_test_item(world):
    cands, fpath, fsha, _ = world
    freeze = load_verified(fpath, fsha)
    some_test = next(c for c in cands if c.thread.startswith("f"))
    with pytest.raises(FreezeError, match="not in the Records file"):
        frozen_qa.sample_anchors([c for c in cands if c is not some_test], freeze, seed=3)


def test_frozen_and_dev_anchors_feed_the_same_question_tool(tmp_path, world):
    cands, fpath, fsha, records = world
    base = ["--records", str(records), "--manifest", str(fpath), "--expect-sha256", fsha, "--seed", "5", "--size", "12"]
    assert devset.main(["anchors", *base, "--out", str(tmp_path / "dev_anchors.jsonl")]) == 0
    assert frozen_qa.main(["anchors", *base, "--out", str(tmp_path / "frozen_anchors.jsonl")]) == 0
    dev_rows = [json.loads(x) for x in (tmp_path / "dev_anchors.jsonl").read_text().splitlines()]
    frz_rows = [json.loads(x) for x in (tmp_path / "frozen_anchors.jsonl").read_text().splitlines()]
    assert {tuple(sorted(r)) for r in dev_rows} == {tuple(sorted(r)) for r in frz_rows} == {tuple(sorted(questions.ANCHOR_FIELDS))}
    assert not {r["record_id"] for r in dev_rows} & {r["record_id"] for r in frz_rows}
    assert owner_only(tmp_path / "frozen_anchors.jsonl")
    fake = FakeAnthropic(question=lambda kw: {"question": "which plan was agreed", "answerable": True})
    for name in ("dev", "frozen"):
        assert questions.main(["draft", "--anchors", str(tmp_path / f"{name}_anchors.jsonl"), "--records", str(records), "--set", name,
                               "--max-cost-usd", "1", "--out", str(tmp_path / f"{name}_drafts.jsonl")], client=fake) == 0
    for name, rows in (("dev", dev_rows), ("frozen", frz_rows)):
        drafted = questions.latest_drafts(questions.read_drafts(tmp_path / f"{name}_drafts.jsonl"))
        assert set(drafted) == {r["record_id"] for r in rows} and {d["set"] for d in drafted.values()} == {name}
        assert all(d["status"] == "ok" for d in drafted.values())


def test_the_frozen_memory_qa_manifest_verifies_and_feeds_describe_frozen(tmp_path, world):
    cands, fpath, fsha, records = world
    freeze = load_verified(fpath, fsha)
    s = frozen_qa.sample_anchors(cands, freeze, seed=3, size=30)
    ids = [rid for _, rid in s.anchors()]
    qa = frozen_qa.build_frozen_qa_manifest(s, {rid: f"question {i}" for i, rid in enumerate(ids[:-1])})
    m = qa.manifest
    assert m["kind"] == frozen_qa.FROZEN_QA_KIND and m["frozen_manifest_sha256"] == fsha and m["no_query"] == 1
    assert all(it["kind"] == "memory_qa" and it["context_ids"] == s.context[it["record_ids"][0]] for it in m["items"])
    p = tmp_path / "qa.json"
    p.write_bytes(canonical_bytes(m))
    v = frozen_qa.load_verified_frozen_qa(p, qa.sha256, freeze)
    lines = tmp_path / "items.jsonl"
    lines.write_text("".join(json.dumps(r) + "\n" for r in frozen_qa.retrieval_items(v.manifest)), encoding="utf-8")
    got_ids, items = frozen_items(freeze.manifest, freeze.frozen, lines)
    assert len(items) == len(m["items"]) and got_ids[0] == "mqa:0001"
    with pytest.raises(FreezeError, match="hashes to"):
        frozen_qa.load_verified_frozen_qa(p, "0" * 64, freeze)
    bad = dict(m, items=[dict(m["items"][0], record_ids=[w.rid("dev0")])])
    pb = tmp_path / "bad.json"
    pb.write_bytes(canonical_bytes(bad))
    with pytest.raises(FreezeError, match="not a test item"):
        frozen_qa.load_verified_frozen_qa(pb, manifest_hash(bad), freeze)


def test_the_frozen_cli_builds_then_writes_items(tmp_path, world, capsys):
    cands, fpath, fsha, records = world
    base = ["--records", str(records), "--manifest", str(fpath), "--expect-sha256", fsha, "--seed", "3", "--size", "10"]
    assert frozen_qa.main(["anchors", *base, "--out", str(tmp_path / "a.jsonl")]) == 0
    anchors = [json.loads(x)["record_id"] for x in (tmp_path / "a.jsonl").read_text().splitlines()]
    q = tmp_path / "q.jsonl"
    q.write_text("".join(json.dumps({"record_id": r, "query": "what happened", "decision": "approved"}) + "\n" for r in anchors))
    capsys.readouterr()
    assert frozen_qa.main(["build", *base, "--queries", str(q), "--out", str(tmp_path / "qa.json")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["items"] == len(anchors) and len(out["frozen_qa_manifest_sha256"]) == 64
    assert frozen_qa.main(["items", "--manifest", str(fpath), "--expect-sha256", fsha, "--qa-manifest", str(tmp_path / "qa.json"),
                           "--expect-qa-sha256", out["frozen_qa_manifest_sha256"], "--out", str(tmp_path / "items.jsonl")]) == 0
    assert len((tmp_path / "items.jsonl").read_text().splitlines()) == len(anchors)


# --- the freeze addendum ----------------------------------------------------------------------------------------

def test_the_freeze_addendum_template_names_both_hashes_and_the_drafting_record():
    text = (REPO / "docs" / "research" / "freeze-addendum-template.md").read_text(encoding="utf-8").casefold()
    for needle in ("frozen manifest sha256", "dev manifest sha256", "frozen memory-qa manifest sha256", "prompt sha256",
                   "claude-sonnet-5-5", "approved as drafted", "edited", "seed", "date", "before any selection run",
                   "must-abstain manifest sha256"):
        assert needle in text, needle
    assert questions.PROMPT_SHA256 in text  # the template states the prompt this code sends
