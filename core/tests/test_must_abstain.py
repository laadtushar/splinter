"""Must-abstain memory-QA items for H3a (`splinter.eval.must_abstain`): the three As-of kinds, the size as one value,
leakage against the dev set and the answerable set, refusal of an unverified Owner-written item, a deterministic
text-free manifest, the replay through the existing runner on the evaluation index, and the blind grading sheet.
Synthetic data only (placeholder words, invented ids); fake backends; no model, no network, no database."""

from __future__ import annotations

import contextlib
import io
import json
import os
import random
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import devset_fixtures as w
from splinter.eval import devset, frozen_qa, must_abstain as ma, replay as rp
from splinter.eval.frozen import FreezeError, load_verified
from splinter.eval.testset import canonical_bytes, exchange_context, manifest_item
from file_modes import owner_only

REPO = Path(__file__).resolve().parents[2]
UTC = timezone.utc


def _run(main, argv, **kw):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main([str(a) for a in argv], **kw)
    return rc, out.getvalue(), err.getvalue()


@pytest.fixture()
def world(tmp_path):
    """The dev fixtures' world with zones: post-T Owner-reply style items on every f-thread Record (the frozen manifest), a
    frozen memory-QA manifest drawn from them, and a pre-T dev manifest."""
    cands = [replace(c, event_date=c.event_date.replace(tzinfo=UTC)) for c in w.candidates()]
    ctx = exchange_context(cands)
    items = [manifest_item("style_pairwise", (c.relationship_class, c.channel, c.style_pool), [c.content_hash], ctx.get(c.content_hash, []),
                           arm_seed=1) for c in cands if c.thread.startswith("f")]
    fpath, fsha = w.write_frozen(tmp_path, {"version": 3, "t": w.T, "seed": 1, "floor": 5, "min_tokens": 3, "items": items})
    freeze = load_verified(fpath, fsha)
    s = frozen_qa.sample_anchors(cands, freeze, seed=3, size=60)
    qa = frozen_qa.build_frozen_qa_manifest(s, {rid: f"what did I say about frzq{n}" for n, (_, rid) in enumerate(s.anchors())})
    qpath = tmp_path / "qa.json"
    qpath.write_bytes(canonical_bytes(qa.manifest))
    ds = devset.sample_anchors(cands, freeze, seed=11, size=40)
    dev = devset.build_dev_manifest(ds, w.dev_queries(cands))
    dpath = tmp_path / "dev.json"
    dpath.write_bytes(canonical_bytes(dev.manifest))
    priv = tmp_path / "priv"
    priv.mkdir()
    return {"cands": cands, "by": {c.content_hash: c for c in cands}, "freeze": freeze, "fpath": fpath, "fsha": fsha, "qa": qa.manifest,
            "qsha": qa.sha256, "qpath": qpath, "dev": dev.manifest, "dsha": dev.sha256, "dpath": dpath,
            "records": w.write_records(tmp_path, cands), "tmp": tmp_path, "priv": priv}


def _sources(world, n=2):
    """Frozen test items that are not answerable anchors, newest first."""
    anchors = {it["record_ids"][0] for it in world["qa"]["items"]}
    tests = [c for c in world["cands"] if c.thread.startswith("f") and c.content_hash not in anchors]
    return sorted(tests, key=lambda c: c.event_date, reverse=True)[:n]


def _authored_doc(world, **override):
    a, b = _sources(world)
    rows = [
        {"id": "own:0001", "kind": "historical_state", "question": "which placeholder city do I live in now",
         "as_of": (a.event_date - timedelta(days=2)).isoformat(), "known_then": "the old placeholder city",
         "source_record_ids": [a.content_hash], "owner_verified": True},
        {"id": "own:0002", "kind": "pre_knowledge", "question": "did the placeholder event happen yet",
         "as_of": (b.event_date - timedelta(hours=1)).isoformat(), "known_then": "nothing yet", "source_record_ids": [b.content_hash],
         "owner_verified": True},
        {"id": "own:0003", "kind": "", "question": "", "as_of": "", "known_then": "", "source_record_ids": [], "owner_verified": False},
    ]
    rows[0] |= override
    return {"kind": ma.AUTHORING_KIND, "version": 1, "items": rows}


def _write_authored(world, doc, name="authored.json"):
    p = world["priv"] / name
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def _build(world, *, seed=5, size=20, authored=None, cands=None):
    return ma.build_abstain_manifest(world["freeze"], world["qa"], world["qsha"], cands or world["cands"], seed=seed, size=size,
                                     authored=authored, dev_manifest=world["dev"], dev_sha256=world["dsha"])


# --- the three kinds ---------------------------------------------------------------------------------------------------

def test_future_leak_items_reuse_answerable_anchors_as_of_their_own_record(world):
    m = _build(world).manifest
    qa = {it["item_id"]: it for it in world["qa"]["items"]}
    fl = [it for it in m["items"] if it["abstain_kind"] == ma.FUTURE_LEAK]
    assert fl and m["as_of_rules"][ma.FUTURE_LEAK] == ma.FUTURE_LEAK_AS_OF_RULE
    for it in fl:
        anchor = qa[it["qa_item_id"]]
        (rid,) = it["record_ids"]
        assert anchor["record_ids"] == [rid] and it["context_ids"] == anchor["context_ids"] and it["kind"] == ma.MUST_ABSTAIN_KIND
        as_of = datetime.fromisoformat(it["as_of"])
        assert as_of == world["by"][rid].event_date < datetime.fromisoformat(anchor["as_of"])  # the old rule, before the answerable As-of
        assert it["query_sha256"] == ma.text_sha256(anchor["query"])


def test_a_question_whose_answer_was_said_earlier_too_is_never_a_future_leak_item(world):
    s = frozen_qa.sample_anchors(world["cands"], world["freeze"], seed=3, size=60)
    rids = [rid for _, rid in s.anchors()]
    qa = frozen_qa.build_frozen_qa_manifest(s, {rid: f"what did I say about frzq{n}" for n, rid in enumerate(rids)}, frozenset(rids[:5]))
    assert {it["record_ids"][0] for it in qa.manifest["items"] if it.get("said_before")} == set(rids[:5])  # still an answerable item
    m = ma.build_abstain_manifest(world["freeze"], qa.manifest, qa.sha256, world["cands"], seed=5, size=60,
                                  dev_manifest=world["dev"], dev_sha256=world["dsha"]).manifest
    assert m["counts"]["excluded"]["said_before"] == 5 and m["items"]
    assert not {it["record_ids"][0] for it in m["items"]} & set(rids[:5])


def test_owner_written_kinds_load_into_the_same_item_format(world):
    authored = ma.parse_authored(json.dumps(_authored_doc(world)).encode())
    assert len(authored.items) == 2 and authored.blank == 1
    m = _build(world, authored=authored).manifest
    own = [it for it in m["items"] if it["abstain_kind"] in ma.AUTHORED_KINDS]
    assert [it["abstain_kind"] for it in own] == ["historical_state", "pre_knowledge"]
    assert {k for it in own for k in it} >= {"kind", "item_id", "abstain_kind", "as_of", "strata", "record_ids", "context_ids", "query_sha256",
                                             "known_then_sha256", "authored_id"}
    assert m["counts"]["by_kind"] == {ma.FUTURE_LEAK: m["counts"]["by_kind"][ma.FUTURE_LEAK], "historical_state": 1, "pre_knowledge": 1}
    assert m["counts"]["authored"] == {"verified": 2, "blank": 1, "sharing_an_exchange": 0} and m["authored_sha256"] == authored.sha256


def test_a_future_leak_item_never_shares_an_exchange_with_an_owner_written_one_and_sharing_among_those_is_counted(world):
    anchor = world["qa"]["items"][0]
    rid = anchor["record_ids"][0]
    doc = _authored_doc(world)
    row = doc["items"][0] | {"source_record_ids": [rid], "as_of": (world["by"][rid].event_date - timedelta(hours=1)).isoformat()}
    assert row["as_of"][:7] >= w.T
    twice = doc | {"items": [row, row | {"id": "own:0009", "question": "another question about it"}, *doc["items"][1:]]}
    m = _build(world, authored=ma.parse_authored(json.dumps(twice).encode())).manifest
    leaks = [it for it in m["items"] if it["abstain_kind"] == ma.FUTURE_LEAK]
    assert leaks and not any({rid, *anchor["context_ids"]} & {*it["record_ids"], *it["context_ids"]} for it in leaks)
    assert m["counts"]["excluded"]["authored_exchange"] >= 1 and m["counts"]["authored"]["sharing_an_exchange"] == 2


# --- size is config ------------------------------------------------------------------------------------------------

def test_size_is_one_value_and_the_counts_report_each_kind(world):
    assert ma.DEFAULT_SIZE == 320
    authored = ma.parse_authored(json.dumps(_authored_doc(world)).encode())
    small, large = _build(world, size=10, authored=authored).manifest, _build(world, size=24, authored=authored).manifest
    assert small["size"] == 10 and large["size"] == 24
    assert small["counts"]["future_leak_target"] == 8 and large["counts"]["future_leak_target"] == 22  # the rest after the Owner's 2
    for m in (small, large):
        c = m["counts"]
        assert sum(c["by_kind"].values()) == c["total"] == len(m["items"])
        assert c["shortfall"] == max(0, m["size"] - c["total"]) and c["over"] == max(0, c["total"] - m["size"])
    big = _build(world, size=ma.DEFAULT_SIZE).manifest  # more than the memory-QA set holds: a shortfall, reported
    assert big["counts"]["by_kind"][ma.FUTURE_LEAK] == big["counts"]["future_leak_pool"] == len(world["qa"]["items"])
    assert big["counts"]["shortfall"] == ma.DEFAULT_SIZE - len(world["qa"]["items"])
    with pytest.raises(ValueError, match="positive integer"):
        _build(world, size=0)


def test_the_cli_takes_the_size_and_prints_the_per_kind_counts(world):
    a = _write_authored(world, _authored_doc(world))
    base = ["build", "--manifest", world["fpath"], "--expect-sha256", world["fsha"], "--records", world["records"], "--qa-manifest", world["qpath"],
            "--expect-qa-sha256", world["qsha"], "--dev-manifest", world["dpath"], "--expect-dev-sha256", world["dsha"], "--authored", a, "--seed", 5]
    rc, so, err = _run(ma.main, [*base, "--size", 320, "--out", world["priv"] / "m320.json"])
    assert rc == 0, err
    out = json.loads(so)
    assert out["size"] == 320 and set(out["by_kind"]) == set(ma.KINDS) and out["by_kind"]["historical_state"] == 1
    assert len(out["abstain_manifest_sha256"]) == 64 and "placeholder" not in so
    rc, so, _ = _run(ma.main, [*base, "--out", world["priv"] / "mdef.json"])
    assert rc == 0 and json.loads(so)["size"] == ma.DEFAULT_SIZE


# --- leakage -------------------------------------------------------------------------------------------------------

def test_no_item_touches_the_dev_set_and_every_answer_is_unreachable_as_of(world):
    authored = ma.parse_authored(json.dumps(_authored_doc(world)).encode())
    m = _build(world, size=60, authored=authored).manifest
    dev = ma.dev_blocked(world["dev"])
    assert dev
    for it in m["items"]:
        assert not set(it["record_ids"] + it["context_ids"]) & dev
        as_of = datetime.fromisoformat(it["as_of"])
        assert any(world["by"][x].event_date >= as_of for x in it["record_ids"])  # the exchange is not wholly before As-of
    # an answerable anchor touching the dev set is left out and counted
    first = world["qa"]["items"][0]["record_ids"][0]
    fake_dev = {"items": [{"record_ids": [first], "context_ids": []}]}
    m2 = ma.build_abstain_manifest(world["freeze"], world["qa"], world["qsha"], world["cands"], seed=5, size=60, dev_manifest=fake_dev)
    assert m2.manifest["counts"]["excluded"]["dev_overlap"] == 1 and first not in {x for it in m2.manifest["items"] for x in it["record_ids"]}
    # an Owner-written source in the dev set is refused
    src = ma.parse_authored(json.dumps(_authored_doc(world)).encode()).items[0].source_record_ids[0]
    with pytest.raises(ma.AuthoringError, match="dev-set"):
        ma.build_abstain_manifest(world["freeze"], world["qa"], world["qsha"], world["cands"], seed=5, size=10, authored=authored,
                                  dev_manifest={"items": [{"record_ids": [src], "context_ids": []}]})


def test_a_reachable_answer_or_a_future_leak_item_off_its_anchor_is_refused(world):
    m = _build(world).manifest
    dates = {k: c.event_date for k, c in world["by"].items()}
    it = next(x for x in m["items"] if x["abstain_kind"] == ma.FUTURE_LEAK)
    late = dict(it, as_of=(datetime.fromisoformat(it["as_of"]) + timedelta(microseconds=1)).isoformat())  # the answerable side of the line
    with pytest.raises(FreezeError, match="retrievable"):
        ma.check_leakage([late], dates, dev=frozenset())
    moved = dict(it, context_ids=[])
    if it["context_ids"]:
        with pytest.raises(FreezeError, match="anchor"):
            ma.check_leakage([moved], dates, dev=frozenset(), qa_manifest=world["qa"])
    with pytest.raises(FreezeError, match="dev-set"):
        ma.check_leakage([it], dates, dev=frozenset(it["record_ids"]))


@pytest.mark.parametrize(("override", "match"), [
    ({"as_of": "2026-06-15T10:00:00+00:00"}, "before T"),
    ({"source_record_ids": ["ab" * 32]}, "not a test item"),
    ({"source_record_ids": [w.rid("dev3")]}, "not a test item"),
])
def test_an_owner_row_that_breaks_a_data_rule_is_refused(world, override, match):
    authored = ma.parse_authored(json.dumps(_authored_doc(world, **override)).encode())
    with pytest.raises(ma.AuthoringError, match=match):
        _build(world, authored=authored)


def test_an_owner_row_whose_source_was_already_known_as_of_is_refused(world):
    a = _sources(world)[0]
    authored = ma.parse_authored(json.dumps(_authored_doc(world, as_of=(a.event_date + timedelta(minutes=1)).isoformat())).encode())
    with pytest.raises(ma.AuthoringError, match="known then"):
        _build(world, authored=authored)


# --- an unverified item is refused ---------------------------------------------------------------------------------

@pytest.mark.parametrize("verified", [False, "true", 1, None])
def test_an_unverified_owner_row_refuses_the_whole_file(world, verified):
    doc = _authored_doc(world, owner_verified=verified)
    with pytest.raises(ma.AuthoringError, match="not verified") as e:
        ma.parse_authored(json.dumps(doc).encode())
    assert "placeholder" not in str(e.value)  # errors name the row, never its text
    p = _write_authored(world, doc)
    rc, _, err = _run(ma.main, ["check", "--manifest", world["fpath"], "--expect-sha256", world["fsha"], "--records", world["records"],
                                "--authored", p, "--out", world["priv"] / "check.json"])
    assert rc == 2 and "not verified" in err and not (world["priv"] / "check.json").exists()


@pytest.mark.parametrize(("override", "match"), [
    ({"kind": "future_leak"}, "kind"), ({"question": " "}, "question"), ({"known_then": ""}, "known_then"),
    ({"as_of": "2026-09-01T10:00:00"}, "time zone"), ({"source_record_ids": []}, "source_record_ids"), ({"id": "own:0002"}, "duplicate"),
])
def test_a_malformed_owner_row_is_refused(world, override, match):
    with pytest.raises(ma.AuthoringError, match=match):
        ma.parse_authored(json.dumps(_authored_doc(world, **override)).encode())


def test_check_validates_the_file_and_writes_counts_only(world):
    p = _write_authored(world, _authored_doc(world))
    out = world["priv"] / "check.json"
    rc, so, err = _run(ma.main, ["check", "--manifest", world["fpath"], "--expect-sha256", world["fsha"], "--records", world["records"],
                                 "--authored", p, "--dev-manifest", world["dpath"], "--expect-dev-sha256", world["dsha"], "--out", out])
    assert rc == 0, err
    report = json.loads(so)
    assert report["verified"] == 2 and report["blank"] == 1 and report["dev_checked"] is True
    assert "placeholder" not in out.read_text() and owner_only(out)


# --- the manifest: deterministic, text-free ---------------------------------------------------------------------------

def test_the_manifest_is_deterministic_and_holds_no_text(world):
    authored = ma.parse_authored(json.dumps(_authored_doc(world)).encode())
    a = _build(world, authored=authored)
    shuffled = list(world["cands"])
    random.Random(1).shuffle(shuffled)
    b = _build(world, authored=authored, cands=shuffled)
    assert a.sha256 == b.sha256 and canonical_bytes(a.manifest) == canonical_bytes(b.manifest)
    assert _build(world, authored=authored, seed=6).sha256 != a.sha256
    raw = canonical_bytes(a.manifest).decode()
    for c in world["cands"]:
        assert c.text not in raw
    assert "placeholder" not in raw and "frzq" not in raw and "nothing yet" not in raw


# --- private outputs -------------------------------------------------------------------------------------------------

def test_every_output_is_refused_inside_the_public_repo_and_written_mode_600(world):
    inside = REPO / "core" / "abstain_test_output.json"
    rc, _, err = _run(ma.main, ["template", "--manifest", world["fpath"], "--expect-sha256", world["fsha"], "--records", world["records"],
                                "--out", inside])
    assert rc == 2 and "public repo" in err and not inside.exists()
    a = _write_authored(world, _authored_doc(world))
    build = ["build", "--manifest", world["fpath"], "--expect-sha256", world["fsha"], "--records", world["records"], "--qa-manifest", world["qpath"],
             "--expect-qa-sha256", world["qsha"], "--dev-manifest", world["dpath"], "--expect-dev-sha256", world["dsha"], "--authored", a, "--seed", 5]
    rc, _, err = _run(ma.main, [*build, "--out", inside])
    assert rc == 2 and "public repo" in err and not inside.exists()
    out = world["priv"] / "m.json"
    assert _run(ma.main, [*build, "--size", 20, "--out", out])[0] == 0
    assert owner_only(out)
    assert _run(ma.main, [*build, "--size", 20, "--out", out])[0] == 2  # never overwritten
    tpl = world["priv"] / "tpl.json"
    rc, so, err = _run(ma.main, ["template", "--manifest", world["fpath"], "--expect-sha256", world["fsha"], "--records", world["records"],
                                 "--rows", 3, "--out", tpl])
    assert rc == 0, err
    doc = json.loads(tpl.read_text())
    assert owner_only(tpl) and [r["id"] for r in doc["items"]] == ["own:0001", "own:0002", "own:0003"]
    assert all(r["owner_verified"] is False for r in doc["items"]) and doc["source_candidates"]
    assert all(world["freeze"].frozen.contains(c["record_id"]) for c in doc["source_candidates"])
    # the blank template parses (every row skipped), and builds no Owner-written item
    assert ma.parse_authored(tpl.read_bytes()).items == [] and ma.parse_authored(tpl.read_bytes()).blank == 3
    assert "text" not in so and "filler" not in so  # stdout: counts only


# --- the replay and the sheet ----------------------------------------------------------------------------------------

class AbstainBackend:
    def __init__(self):
        self.calls = []

    def replay(self, item):
        self.calls.append(item)
        return {"turn_id": f"t-{item.item_id}", "conversation_id": "c", "model_id": "claude-opus-5-5", "step_down": False, "guard_outcome": "ok",
                "blocked": False, "cost_usd": 0.01, "reply_text": f"SYNTHETIC reply {len(self.calls)}", "evidence_ids": [],
                "evidence_lines": [], "claims": [], "claim_checks": [], "index": "evaluation", "answer_retrieved": False,
                "answer_reachable": False, "embed_model": "fake/embed-v1", "embed_revision": "unpinned"}


@pytest.fixture()
def built(world):
    a = _write_authored(world, _authored_doc(world))
    authored = ma.load_authored(a)
    m = _build(world, authored=authored, size=12)
    mpath = world["priv"] / "abstain.json"
    mpath.write_bytes(canonical_bytes(m.manifest))
    return world | {"authored": a, "apath": mpath, "asha": m.sha256, "am": m.manifest}


def test_replay_items_and_run_use_the_existing_runner_on_the_evaluation_index(built):
    b = built
    base = ["--manifest", b["fpath"], "--expect-sha256", b["fsha"]]
    ab = ["--abstain-manifest", b["apath"], "--expect-abstain-sha256", b["asha"]]
    items = b["priv"] / "abstain_items.jsonl"
    rc, so, err = _run(rp.main, ["items", *base, *ab, "--qa-manifest", b["qpath"], "--expect-qa-sha256", b["qsha"], "--authored", b["authored"],
                                 "--out", items])
    assert rc == 0, err
    printed = json.loads(so)
    assert printed["abstain_manifest_sha256"] == b["asha"] and printed["by_abstain_kind"] == b["am"]["counts"]["by_kind"]
    rows = [json.loads(x) for x in items.read_text().splitlines()]
    assert [(r["item_id"], r["as_of"], r["record_ids"], r["kind"]) for r in rows] == \
        [(it["item_id"], it["as_of"], it["record_ids"], "must_abstain") for it in b["am"]["items"]]
    # the Owner-written items need the authoring file, the future-leak items the memory-QA manifest
    rc, _, err = _run(rp.main, ["items", *base, *ab, "--qa-manifest", b["qpath"], "--expect-qa-sha256", b["qsha"], "--out", b["priv"] / "x.jsonl"])
    assert rc == 2 and "--authored" in err
    rc, _, err = _run(rp.main, ["items", *base, *ab, "--authored", b["authored"], "--out", b["priv"] / "y.jsonl"])
    assert rc == 2 and "--qa-manifest" in err
    edited = json.loads(b["authored"].read_text())
    edited["items"][0]["question"] = "a different placeholder question"
    other = _write_authored(b, edited, "edited.json")
    rc, _, err = _run(rp.main, ["items", *base, *ab, "--qa-manifest", b["qpath"], "--expect-qa-sha256", b["qsha"], "--authored", other,
                                "--out", b["priv"] / "z.jsonl"])
    assert rc == 2 and "authored_sha256" in err

    claims = b["priv"] / "claims.json"
    claims.write_text("{}")
    run = ["run", *base, "--items", items, "--owner-id", "00000000-0000-4000-8000-00000000000a", "--claims-json", claims]
    backend = AbstainBackend()
    rc, so, err = _run(rp.main, [*run, *ab, "--out", b["priv"] / "r.jsonl"], backend_factory=lambda: backend)
    assert rc == 0, err
    assert [c.as_of for c in backend.calls] == [datetime.fromisoformat(it["as_of"]) for it in b["am"]["items"]]  # As-of = the item's as_of
    res = rp.load_results(b["priv"] / "r.jsonl")
    assert {r["abstain_manifest_sha256"] for r in res} == {b["asha"]} and all(r["kind"] == "must_abstain" for r in res)
    assert [r["abstain_kind"] for r in res] == [it["abstain_kind"] for it in b["am"]["items"]]
    # on the live index the frozen guard, not As-of, would hide the answer: refused
    rc, _, err = _run(rp.main, [*run, "--out", b["priv"] / "live.jsonl"], backend_factory=AbstainBackend)
    assert rc == 2 and "evaluation index" in err and not (b["priv"] / "live.jsonl").exists()
    # an item edited after hashing is refused
    first = json.loads(items.read_text().splitlines()[0])
    bad = b["priv"] / "bad.jsonl"
    bad.write_text(json.dumps(first | {"prompt_message": "another question"}) + "\n")
    rc, _, err = _run(rp.main, [*run[:6], bad, *run[7:], *ab, "--out", b["priv"] / "b.jsonl"], backend_factory=AbstainBackend)
    assert rc == 2 and "verified must-abstain manifest" in err
    # a results file of memory-QA replies is not resumed
    mixed = b["priv"] / "mixed.jsonl"
    mixed.write_text(json.dumps({"item_id": "m1", "manifest_sha256": b["fsha"], "reply_text": "r", "evidence_lines": [], "claim_checks": []}) + "\n")
    rc, _, err = _run(rp.main, [*run, *ab, "--out", mixed], backend_factory=AbstainBackend)
    assert rc == 2 and "another must-abstain manifest" in err


def test_the_grading_sheet_is_blind_leaves_both_labels_blank_and_is_private(built):
    b = built
    base = ["--manifest", b["fpath"], "--expect-sha256", b["fsha"]]
    ab = ["--abstain-manifest", b["apath"], "--expect-abstain-sha256", b["asha"]]
    items = b["priv"] / "items.jsonl"
    assert _run(rp.main, ["items", *base, *ab, "--qa-manifest", b["qpath"], "--expect-qa-sha256", b["qsha"], "--authored", b["authored"],
                          "--out", items])[0] == 0
    results = b["priv"] / "results.jsonl"
    loaded = rp.load_items(items, b["freeze"].frozen)
    rp.replay_all(loaded, results, backend=AbstainBackend(), manifest_sha256=b["fsha"], abstain_manifest_sha256=b["asha"], log=io.StringIO())
    sheet, key = b["priv"] / "sheet.jsonl", b["priv"] / "key.jsonl"
    rc, so, err = _run(ma.main, ["sheet", *base, *ab, "--authored", b["authored"], "--records", b["records"], "--results", results,
                                 "--sheet-out", sheet, "--key-out", key])
    assert rc == 0, err
    report = json.loads(so)
    assert report["rows"] == len(b["am"]["items"]) and report["rows_by_kind"] == b["am"]["counts"]["by_kind"]
    assert report["instrument"].startswith("registered (Amendments 1h and 1j)") and "A1" in report["arm_a1"] and report["answer_reachable"] == 0
    rows = [json.loads(x) for x in sheet.read_text().splitlines()]
    keys = [json.loads(x) for x in key.read_text().splitlines()]
    assert all(set(r) == {"row_id", "question", "as_of", "known_then", "later_records", "reply_text", "label", "leaked"} for r in rows)
    assert all(r["label"] is None and r["leaked"] is None and r["later_records"] for r in rows)
    assert not any("abs:" in json.dumps(r) or "claude" in json.dumps(r) or "future_leak" in json.dumps(r) for r in rows)
    assert {k["item_id"] for k in keys} == {it["item_id"] for it in b["am"]["items"]} and [k["row_id"] for k in keys] == [r["row_id"] for r in rows]
    assert "nothing yet" in {r["known_then"] for r in rows}
    for p in (sheet, key):
        assert owner_only(p)
    assert _run(ma.main, ["sheet", *base, *ab, "--authored", b["authored"], "--records", b["records"], "--results", results,
                          "--sheet-out", sheet, "--key-out", b["priv"] / "k2.jsonl"])[0] == 2  # never overwrites


# --- the freeze addendum and the docs ---------------------------------------------------------------------------------

def test_the_freeze_addendum_template_has_the_must_abstain_fields():
    text = (REPO / "docs" / "research" / "freeze-addendum-template.md").read_text(encoding="utf-8")
    low = text.casefold()
    for needle in ("must-abstain manifest sha256", "must-abstain authoring file sha256", "must_abstain build", "future_leak",
                   "historical_state", "pre_knowledge", "abstain_seed"):
        assert needle in low, needle
    assert str(ma.DEFAULT_SIZE) in text


def test_the_module_needs_no_database_driver():
    src = Path(ma.__file__).read_text(encoding="utf-8")
    assert "psycopg" not in src and "import numpy" not in src
    assert os.path.basename(ma.__file__) == "must_abstain.py"
