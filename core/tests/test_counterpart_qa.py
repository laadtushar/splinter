"""The second memory-QA sample, on Counterpart Records (Amendment 2c): eligibility, the manifests, the question path that
sends nothing to a model, the refusals, and that the two samples are never pooled. Synthetic data only."""

from __future__ import annotations

import contextlib
import io
import json
from datetime import datetime, timedelta, timezone

import pytest

from splinter.eval import counterpart_qa as cq
from splinter.eval import frozen_qa, mqa_score, must_abstain, questions, replay as rp, s9_grader
from splinter.eval.frozen import FreezeError, VerifiedFreeze
from splinter.eval.testset import Candidate, FrozenTestSet, canonical_bytes, manifest_hash

UTC = timezone.utc
T = "2026-10"
SECRET = "lantern"  # in every Counterpart text and nowhere else
THEM = "Person-aaaaaaaa"


def rec(rid, when, author="owner", quotable=True, vault=(), text=None):
    text = text or (f"owner reply about the harbour {rid}" if author == "owner" else f"the {SECRET} is under the stairs {rid}")
    return Candidate(rid * 1, when, "whatsapp", "friends", "casual_chat", quotable, vault, text, "th", 0, author)


def h(n: int) -> str:
    return f"{n:064x}"


def world():
    """Six exchanges: n is the Owner's reply (the test item), 100 + n its Counterpart neighbour. Exchange 1 has a second
    neighbour; 2 is context-only; 3 is Vault; 4 is before T; 5 has an Owner neighbour only; 6 is too short."""
    day = datetime(2026, 11, 3, 10, tzinfo=UTC)
    cands, items = [], []

    def exchange(n, neighbours, when):
        cands.append(rec(h(n), when))
        cands.extend(neighbours)
        items.append({"kind": "style_pairwise", "record_ids": [h(n)], "context_ids": [c.content_hash for c in neighbours],
                      "item_id": f"style:{n}"})

    def nb(n, when, **kw):
        return rec(h(n), when - timedelta(minutes=5), **{"author": THEM} | kw)

    exchange(1, [nb(101, day), nb(201, day)], day)
    exchange(2, [nb(102, day, quotable=False)], day)
    exchange(3, [nb(103, day, vault=("health",))], day)
    early = datetime(2026, 8, 3, 10, tzinfo=UTC)
    exchange(4, [nb(104, early)], early)
    exchange(5, [nb(105, day, author="owner")], day)
    exchange(6, [nb(106, day, text="ok sure")], day)
    for n in (7, 8, 9):
        exchange(n, [nb(100 + n, day + timedelta(days=n))], day + timedelta(days=n))
    cands.append(rec(h(300), day, author=THEM))  # a Counterpart Record in no test item's exchange
    manifest = {"t": T, "floor": 1, "min_tokens": 3, "items": items}
    frozen = FrozenTestSet((i["record_ids"][0] for i in items), manifest_hash(manifest),
                           (x for i in items for x in i["context_ids"]))
    return cands, VerifiedFreeze(manifest, frozen, manifest_hash(manifest))


def drawn(seed=1, order=None):
    cands, freeze = world()
    return frozen_qa.sample_anchors(order(cands) if order else cands, freeze, seed=seed, sample_label=cq.SAMPLE), freeze


def built(seed=1):
    s, freeze = drawn(seed)
    qa = frozen_qa.build_frozen_qa_manifest(s, {rid: f"what did they say {i}" for i, (_, rid) in enumerate(s.anchors())})
    return qa, freeze, s


def test_only_full_consent_counterpart_neighbours_after_t_one_per_exchange():
    s, freeze = drawn()
    ids = {rid for _, rid in s.anchors()}
    assert len(ids) == 4 and len(ids & {h(101), h(201)}) == 1 and {h(107), h(108), h(109)} <= ids
    assert all(freeze.frozen.blocks(r) and not freeze.frozen.contains(r) for r in ids)
    assert s.excluded == {"owner_or_unknown_author": 1, "not_full_consent": 1, "ineligible_or_duplicate": 2, "before_t": 1, "same_exchange": 1}
    assert s.sample == cq.SAMPLE and s.size == cq.DEFAULT_SIZE
    one = next(r for r in ids if r in (h(101), h(201)))
    assert set(s.context[one]) == {h(1), h(101), h(201)} - {one}


def test_the_draw_does_not_depend_on_record_order_and_does_on_the_seed():
    a, _ = drawn()
    b, _ = drawn(order=lambda c: list(reversed(c)))
    assert a.anchors() == b.anchors() and a.as_of == b.as_of
    assert len({tuple(drawn(seed)[0].anchors()) for seed in range(1, 12)}) == 2  # exchange 1's two neighbours


def test_a_missing_record_refuses_and_names_no_text():
    cands, freeze = world()
    with pytest.raises(FreezeError) as e:
        frozen_qa.sample_anchors([c for c in cands if c.content_hash != h(107)], freeze, seed=1, sample_label=cq.SAMPLE)
    assert SECRET not in str(e.value)


def test_the_manifest_names_its_sample_and_the_registered_one_carries_no_field(tmp_path):
    qa, freeze, s = built()
    assert qa.manifest["sample"] == cq.SAMPLE and all(it["item_id"].startswith("mqc:") for it in qa.manifest["items"])
    assert SECRET not in canonical_bytes(qa.manifest).decode()
    cands, _ = world()
    reg = frozen_qa.sample_anchors(cands, freeze, seed=1)
    m = frozen_qa.build_frozen_qa_manifest(reg, {rid: "what did i say" for _, rid in reg.anchors()}).manifest
    assert "sample" not in m and all(it["item_id"].startswith("mqa:") for it in m["items"])
    assert all(freeze.frozen.contains(it["record_ids"][0]) for it in m["items"])  # never a Counterpart's


def _verify(tmp_path, manifest, freeze):
    path = tmp_path / "qa.json"
    path.write_bytes(canonical_bytes(manifest))
    return frozen_qa.load_verified_frozen_qa(path, manifest_hash(manifest), freeze)


@pytest.mark.parametrize("change", [
    lambda m: m.pop("sample"),  # a counterpart manifest passed off as the registered one
    lambda m: m.update(sample="other"),
    lambda m: m["items"][0].update(record_ids=[h(1)]),  # a test item (the Owner's reply)
    lambda m: m["items"][0].update(record_ids=[h(300)]),  # not held back by the frozen set
    lambda m: m["items"][0].update(item_id="mqa:0001"),
])
def test_verification_refuses_a_mixed_or_unguarded_manifest(tmp_path, change):
    qa, freeze, _ = built()
    assert _verify(tmp_path, qa.manifest, freeze).sha256 == qa.sha256
    m = json.loads(canonical_bytes(qa.manifest))
    change(m)
    with pytest.raises(FreezeError):
        _verify(tmp_path, m, freeze)


def test_replay_loads_neighbours_for_this_sample_only():
    qa, freeze, _ = built()
    lines = [json.dumps(it) for it in rp.qa_replay_items(qa.manifest)]
    items = rp.load_items("\n".join(lines).encode(), freeze.frozen)
    rp.check_qa_items(items, qa.manifest)
    for bad in ({"record_ids": [h(1)]}, {"record_ids": [h(300)]}, {"item_id": "mqa:0001"}, {"kind": "style_pairwise"}):
        with pytest.raises(FreezeError):
            rp.load_items(json.dumps(json.loads(lines[0]) | bad).encode(), freeze.frozen)


def test_future_leak_items_take_their_own_ids_and_no_authored_ones():
    qa, freeze, _ = built()
    cands, _ = world()
    m = must_abstain.build_abstain_manifest(freeze, qa.manifest, qa.sha256, cands, seed=2).manifest
    assert m["sample"] == cq.SAMPLE and len(m["items"]) == len(qa.manifest["items"])
    assert all(it["item_id"].startswith("absc:") and it["abstain_kind"] == "future_leak" for it in m["items"])
    with pytest.raises(FreezeError, match="no --authored"):
        must_abstain.build_abstain_manifest(freeze, qa.manifest, qa.sha256, cands, seed=2, authored=must_abstain.Authored(["x"], 0, "d"))


def test_modal_is_recognised():
    assert not cq.on_modal({}) and cq.on_modal({"MODAL_TASK_ID": "ta-1"}) and cq.on_modal({"MODAL_IS_REMOTE": "1"})


def _run(main, argv, **kw):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main([str(a) for a in argv], **kw)
    return rc, out.getvalue() + err.getvalue()


class NoClient:
    def __getattr__(self, name):
        raise AssertionError("a counterpart Record was about to be sent to a model")


def _records_file(tmp_path, cands):
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps({"content_hash": c.content_hash, "event_date": c.event_date.isoformat(), "channel": c.channel,
                                        "relationship_class": c.relationship_class, "style_pool": c.style_pool, "quotable": c.quotable,
                                        "vault_kinds": list(c.vault_kinds), "text": c.text, "thread": c.thread, "order": c.order,
                                        "author": c.author, "source_kind": c.channel}) + "\n" for c in cands), encoding="utf-8")
    return path


def _anchor_file(tmp_path, s, name="anchors.jsonl", sample=cq.SAMPLE):
    path = tmp_path / name
    path.write_text("".join(json.dumps({"record_id": rid, "relationship_class": k[0], "channel": k[1], "style_pool": k[2]}
                                       | ({"sample": sample} if sample else {})) + "\n" for k, rid in s.anchors()), encoding="utf-8")
    return path


def test_questions_for_this_sample_are_the_owners_own_and_nothing_is_sent(tmp_path):
    s, _ = drawn()
    cands, _ = world()
    records, anchors = _records_file(tmp_path, cands), _anchor_file(tmp_path, s)
    rc, out = _run(questions.main, ["draft", "--set", "counterpart", "--anchors", anchors, "--records", records,
                                    "--out", tmp_path / "drafts.jsonl"], client=NoClient())
    assert rc == 0 and json.loads(out)["sent_to_a_model"] == 0 and SECRET not in out
    assert SECRET not in (tmp_path / "drafts.jsonl").read_text(encoding="utf-8")
    rc, out = _run(questions.main, ["review", "--drafts", tmp_path / "drafts.jsonl", "--records", records, "--out", tmp_path / "review.csv"])
    assert rc == 0 and SECRET not in out and SECRET in (tmp_path / "review.csv").read_text(encoding="utf-8-sig")
    assert "nothing was sent to any model" in (tmp_path / "review.csv.README.txt").read_text(encoding="utf-8")
    rows = questions.read_review(tmp_path / "review.csv")
    for i, r in enumerate(rows):
        r["decision"], r["edited_query"] = "edit", f"where did they put item {i}"
    applied = questions.apply_review(rows, questions.read_drafts(tmp_path / "drafts.jsonl"))
    assert applied.counts["edited"] == len(rows) == len(s.anchors()) and applied.summary["model"] is None


@pytest.mark.parametrize("set_name", ["frozen", "dev"])
def test_counterpart_anchors_are_refused_by_the_drafting_sets(tmp_path, set_name):
    s, _ = drawn()
    cands, _ = world()
    rc, out = _run(questions.main, ["draft", "--set", set_name, "--anchors", _anchor_file(tmp_path, s), "--records",
                                    _records_file(tmp_path, cands), "--max-cost-usd", "1", "--out", tmp_path / "d.jsonl"], client=NoClient())
    assert rc == 2 and "counterpart anchors" in out


def test_the_frozen_set_never_sends_a_record_that_is_not_the_owners(tmp_path):
    s, _ = drawn()
    cands, _ = world()
    anchors = questions.load_anchors(_anchor_file(tmp_path, s, sample=None))  # the sample's name stripped
    run = questions.draft(NoClient(), anchors, {c.content_hash: c for c in cands}, tmp_path / "d.jsonl", max_cost_usd=1,
                          set_name="frozen", anchors_sha256="a" * 64)
    assert [r["status"] for r in run.rows] == [questions.NOT_SENT] * len(anchors)


def test_the_set_needs_its_own_anchors(tmp_path):
    s, _ = drawn()
    cands, _ = world()
    rc, _out = _run(questions.main, ["draft", "--set", "counterpart", "--anchors", _anchor_file(tmp_path, s, sample=None), "--records",
                                     _records_file(tmp_path, cands), "--out", tmp_path / "d.jsonl"], client=NoClient())
    assert rc == 2


def _sheet(prefix, abstain=False):
    sheet = [{"row_id": "q1", "label": "CORRECT"} | ({"leaked": False} if abstain else {})]
    key = [{"row_id": "q1", "item_id": f"{prefix}:0001", "arm": "A3", "results_sha256": "s", "record_ids": [h(101)], "exchanges": [h(101)],
            "abstain_kind": "future_leak" if abstain else None}]
    return sheet, key


@pytest.mark.parametrize(("prefix", "label"), [("mqa", cq.SAMPLE), ("mqc", None), ("abs", cq.SAMPLE), ("absc", None)])
def test_the_scorer_never_mixes_the_samples(prefix, label):
    abstain = prefix.startswith("abs")
    sheet, key = _sheet(prefix, abstain)
    with pytest.raises(mqa_score.ScoreError, match="never pooled"):
        mqa_score.join(sheet, key, ["s"], abstain=abstain, what="x", sample_label=label)


def test_the_counterpart_report_is_descriptive_and_names_no_hypothesis():
    ans = mqa_score.join(*_sheet("mqc"), ["s"], abstain=False, what="a", sample_label=cq.SAMPLE)
    ab = mqa_score.join(*_sheet("absc", True), ["s"], abstain=True, what="b", sample_label=cq.SAMPLE)
    r = mqa_score.counterpart_score(ans, ab, reps=50)
    assert r["descriptive"] and r["holm_family"] is None and not any(k.startswith("H") for k in r)
    assert r["accuracy"]["A3"]["estimate"] == 1.0 and r["accuracy"]["A3"]["wilson95"] and r["abstained_on_answerable"]["A3"]["k"] == 0
    assert r["abstained_on_must_abstain"]["A3"]["k"] == 0 and r["leak_rate"]["A3"]["n"] == 1


def test_h2a_and_h2b_refuse_this_sample(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps({"item_id": "mqc:0001", "manifest_sha256": "0" * 64, "reply_text": "x", "evidence_lines": [], "claim_checks": []}) + "\n", encoding="utf-8")
    rc, out = _run(s9_grader.main, ["h2b-sheet", "--results", path, "--sheet-out", tmp_path / "s", "--key-out", tmp_path / "k"])
    assert rc == 2 and "counterpart" in out


def test_the_default_size_has_the_precision_the_runbook_states():
    lo, hi = mqa_score.wilson(int(0.8 * cq.DEFAULT_SIZE), cq.DEFAULT_SIZE)
    assert 0.063 < (hi - lo) / 2 < 0.065


def test_replay_run_refuses_this_sample_inside_a_modal_container(tmp_path, monkeypatch):
    qa, freeze, _ = built()
    frozen_path = tmp_path / "frozen.json"
    frozen_path.write_bytes(canonical_bytes(freeze.manifest))
    qa_path = tmp_path / "qa.json"
    qa_path.write_bytes(canonical_bytes(qa.manifest))
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps(it) + "\n" for it in rp.qa_replay_items(qa.manifest)), encoding="utf-8")
    monkeypatch.setenv("MODAL_TASK_ID", "ta-synthetic")
    rc, out = _run(rp.main, ["run", "--manifest", frozen_path, "--expect-sha256", freeze.sha256, "--qa-manifest", qa_path,
                             "--expect-qa-sha256", qa.sha256, "--items", items, "--owner-id", "o", "--claims-json", tmp_path / "c.json",
                             "--out", tmp_path / "results.jsonl"], backend_factory=lambda: pytest.fail("a backend was built"))
    assert rc == 2 and "not replayed on Modal" in out and SECRET not in out and not (tmp_path / "results.jsonl").exists()


def test_no_retrieval_selection_file_for_this_sample(tmp_path):
    qa, freeze, _ = built()
    (tmp_path / "frozen.json").write_bytes(canonical_bytes(freeze.manifest))
    (tmp_path / "qa.json").write_bytes(canonical_bytes(qa.manifest))
    rc, out = _run(frozen_qa.main, ["items", "--manifest", tmp_path / "frozen.json", "--expect-sha256", freeze.sha256,
                                    "--qa-manifest", tmp_path / "qa.json", "--expect-qa-sha256", qa.sha256, "--out", tmp_path / "i.jsonl"])
    assert rc == 2 and "never used for retrieval selection" in out and not (tmp_path / "i.jsonl").exists()
