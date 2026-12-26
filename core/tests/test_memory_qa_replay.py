"""The memory-QA replay, the parts without a database: the answerable As-of rule both memory-QA manifests use, `replay
items --qa-manifest` and `run --qa-manifest` (checked against the verified memory-QA manifest, refused on the live
index), the blind memory-QA grading sheet, and the boundary that keeps the evaluation index away from every live path.
Synthetic data only; fake backends; no model, no network, no database driver."""

from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import devset_fixtures as w
from splinter.eval import devset, frozen_qa, replay as rp, s9_grader as grader
from splinter.eval.frozen import FreezeError, load_verified
from splinter.eval.testset import (ANSWERABLE_AS_OF_RULE, Candidate, answerable_as_of, canonical_bytes, exchange_context, manifest_hash,
                                   manifest_item, newest_visible)

PACKAGE = Path(rp.__file__).resolve().parents[1]
US = timedelta(microseconds=1)


# --- the As-of rule ------------------------------------------------------------------------------------------------

def test_an_answerable_as_of_is_one_microsecond_after_the_answers_exchange():
    t0 = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)
    assert answerable_as_of(t0) == t0 + US
    assert answerable_as_of(t0, [t0 - timedelta(minutes=5), t0 + timedelta(minutes=10)]) == t0 + timedelta(minutes=10) + US
    assert newest_visible(answerable_as_of(t0)) == t0  # the newest instant a retrieval As-of then can see is the exchange's end


def _world_with_a_later_neighbour(tmp_path):
    """The dev fixtures' world plus a post-T exchange whose test item (the Owner's answer) is followed by a reaction, so
    the exchange ends after the item: its As-of must be after the reaction, not after the item."""
    cands = [replace(c, event_date=c.event_date.replace(tzinfo=timezone.utc)) for c in w.candidates()]  # a replay's As-of needs a zone
    t = datetime(2026, 8, 4, 9, 0, tzinfo=timezone.utc)
    extra = [w._cand("g0", t, "g", 0, "a question with words in g thread"), w._cand("g1", t + timedelta(minutes=5), "g", 1, "the answer with words in g thread"),
             w._cand("g2", t + timedelta(minutes=10), "g", 2, "a reaction with words in g thread")]
    cands += extra
    ctx = exchange_context(cands)
    items = [manifest_item("style_pairwise", (c.relationship_class, c.channel, c.style_pool), [c.content_hash], ctx.get(c.content_hash, []), arm_seed=1)
             for c in cands if c.thread.startswith("f") or c.content_hash == w.rid("g1")]
    fpath, fsha = w.write_frozen(tmp_path, {"version": 3, "t": w.T, "seed": 1, "floor": 5, "min_tokens": 3, "items": items})
    return cands, load_verified(fpath, fsha), fpath, fsha


def test_the_frozen_draw_takes_one_item_per_exchange(tmp_path):
    """Three replies of the Owner in one exchange are three test items and at most one memory question: H3a's test treats items as
    independent (review, 26 December 2026: 320 items came from 218 exchanges in an invented world)."""
    cands = [replace(c, event_date=c.event_date.replace(tzinfo=timezone.utc)) for c in w.candidates()]
    t = datetime(2026, 8, 4, 9, 0, tzinfo=timezone.utc)
    burst = [w._cand(f"b{k}", t + timedelta(minutes=k), "b", k, f"answer number {k} with words in b thread") for k in range(3)]
    cands += burst
    ctx = exchange_context(cands)
    assert all(len(ctx[b.content_hash]) == 2 for b in burst)
    items = [manifest_item("style_pairwise", (c.relationship_class, c.channel, c.style_pool), [c.content_hash], ctx.get(c.content_hash, []), arm_seed=1)
             for c in cands if c.thread.startswith("f") or c.thread == "b"]
    fpath, fsha = w.write_frozen(tmp_path, {"version": 3, "t": w.T, "seed": 1, "floor": 5, "min_tokens": 3, "items": items})
    freeze, picks = load_verified(fpath, fsha), set()
    for seed in range(12):
        s = frozen_qa.sample_anchors(cands, freeze, seed=seed, size=500)
        ids = [rid for _, rid in s.anchors()]
        exchanges = [min([rid, *ctx[rid]]) for rid in ids]
        assert len(set(exchanges)) == len(exchanges) and s.excluded["same_exchange"] >= 2
        assert s.pool_size + sum(s.excluded.values()) == s.test_items
        picks |= {b.content_hash for b in burst} & set(ids)
    assert len(picks) > 1  # the seed picks which one, not its place in the exchange


def test_frozen_memory_qa_items_take_the_answerable_as_of_and_record_the_rule(tmp_path):
    cands, freeze, *_ = _world_with_a_later_neighbour(tmp_path)
    by = {c.content_hash: c for c in cands}
    s = frozen_qa.sample_anchors(cands, freeze, seed=3, size=500)
    ids = [rid for _, rid in s.anchors()]
    assert w.rid("g1") in ids
    qa = frozen_qa.build_frozen_qa_manifest(s, {rid: f"question {n}" for n, rid in enumerate(ids)})
    m = qa.manifest
    assert m["version"] == frozen_qa.FROZEN_QA_VERSION == 3 and m["as_of_rule"] == ANSWERABLE_AS_OF_RULE
    for it in m["items"]:
        (rid,) = it["record_ids"]
        want = answerable_as_of(by[rid].event_date, [by[n].event_date for n in it["context_ids"]])
        assert datetime.fromisoformat(it["as_of"]) == want > by[rid].event_date
    g1 = next(it for it in m["items"] if it["record_ids"] == [w.rid("g1")])
    assert datetime.fromisoformat(g1["as_of"]) == by[w.rid("g2")].event_date + US  # after the reaction, the exchange's end
    # a Records file missing a drawn item's neighbour refuses the draw: its As-of could not be known
    with pytest.raises(FreezeError, match="neighbour"):
        frozen_qa.sample_anchors([c for c in cands if c.content_hash != w.rid("g2")], freeze, seed=3, size=500)


def test_a_memory_qa_manifest_from_before_the_rule_is_refused(tmp_path):
    cands, freeze, *_ = _world_with_a_later_neighbour(tmp_path)
    s = frozen_qa.sample_anchors(cands, freeze, seed=3, size=40)
    m = dict(frozen_qa.build_frozen_qa_manifest(s, {rid: "q" for _, rid in s.anchors()}).manifest)
    old = {k: v for k, v in m.items() if k != "as_of_rule"} | {"version": 1}
    p = tmp_path / "old_qa.json"
    p.write_bytes(canonical_bytes(old))
    with pytest.raises(FreezeError, match="predates the answerable As-of rule"):
        frozen_qa.load_verified_frozen_qa(p, manifest_hash(old), freeze)


def test_a_memory_qa_item_dated_before_t_is_refused_whatever_hash_was_published(tmp_path):
    cands, freeze, *_ = _world_with_a_later_neighbour(tmp_path)
    s = frozen_qa.sample_anchors(cands, freeze, seed=3, size=40)
    m = json.loads(canonical_bytes(frozen_qa.build_frozen_qa_manifest(s, {rid: "q" for _, rid in s.anchors()}).manifest))
    m["items"][0]["as_of"] = "2020-01-01T00:00:00+00:00"
    p = tmp_path / "edited_qa.json"
    p.write_bytes(canonical_bytes(m))
    with pytest.raises(FreezeError, match="before T"):
        frozen_qa.load_verified_frozen_qa(p, manifest_hash(m), freeze)


def test_dev_items_take_the_same_as_of_rule_and_never_see_t(tmp_path):
    cands = w.candidates()
    by = {c.content_hash: c for c in cands}
    fpath, fsha = w.write_frozen(tmp_path, w.frozen_manifest(cands))
    freeze = load_verified(fpath, fsha)
    s = devset.sample_anchors(cands, freeze, seed=11, size=60)
    dev = devset.build_dev_manifest(s, w.dev_queries(cands))
    assert dev.manifest["version"] == devset.DEV_VERSION == 2 and dev.manifest["as_of_rule"] == ANSWERABLE_AS_OF_RULE
    for it in dev.manifest["items"]:
        (rid,) = it["record_ids"]
        as_of = datetime.fromisoformat(it["as_of"])
        assert as_of == answerable_as_of(by[rid].event_date, [by[n].event_date for n in it["context_ids"]])
        assert newest_visible(as_of) < w.T_START  # nothing the item can see As-of is at or after T
    p = tmp_path / "dev.json"
    p.write_bytes(canonical_bytes(dev.manifest))
    assert devset.load_verified_dev(p, dev.sha256, freeze).sha256 == dev.sha256


# --- replay items and run with --qa-manifest --------------------------------------------------------------------------

def _run(main, argv, **kw):
    import contextlib

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main([str(a) for a in argv], **kw)
    return rc, out.getvalue(), err.getvalue()


@pytest.fixture()
def qa_world(tmp_path):
    cands, freeze, fpath, fsha = _world_with_a_later_neighbour(tmp_path)
    s = frozen_qa.sample_anchors(cands, freeze, seed=3, size=40)
    qa = frozen_qa.build_frozen_qa_manifest(s, {rid: f"what did I say in note {n}" for n, (_, rid) in enumerate(s.anchors())})
    qpath = tmp_path / "qa.json"
    qpath.write_bytes(canonical_bytes(qa.manifest))
    records = w.write_records(tmp_path, cands)
    return {"fpath": fpath, "fsha": fsha, "qpath": qpath, "qsha": qa.sha256, "qa": qa.manifest, "records": records, "tmp": tmp_path}


class QABackend:
    def __init__(self, retrieved=True):
        self.calls, self.retrieved = [], retrieved

    def replay(self, item):
        self.calls.append(item)
        return {"turn_id": f"t-{item.item_id}", "conversation_id": "c", "model_id": "claude-opus-5-5", "step_down": False, "guard_outcome": "ok",
                "blocked": False, "cost_usd": 0.01, "reply_text": f"SYNTHETIC answer {len(self.calls)}", "evidence_ids": list(item.record_ids),
                "evidence_lines": ["2026-08-04 owner: synthetic"], "claims": [], "claim_checks": [], "index": "evaluation",
                "answer_retrieved": self.retrieved, "answer_reachable": True, "embed_model": "fake/embed-v1", "embed_revision": "unpinned"}


def test_replay_items_with_a_qa_manifest_writes_exactly_its_items(qa_world):
    q = qa_world
    out = q["tmp"] / "qa_items.jsonl"
    base = ["items", "--manifest", q["fpath"], "--expect-sha256", q["fsha"], "--qa-manifest", q["qpath"], "--expect-qa-sha256", q["qsha"]]
    rc, so, err = _run(rp.main, [*base, "--out", out])
    assert rc == 0, err
    printed = json.loads(so)
    assert printed["qa_manifest_sha256"] == q["qsha"] and printed["by_kind"] == {"memory_qa": len(q["qa"]["items"])}
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(r["item_id"], r["prompt_message"], r["as_of"], r["record_ids"], r["kind"]) for r in rows] == \
        [(it["item_id"], it["query"], it["as_of"], it["record_ids"], "memory_qa") for it in q["qa"]["items"]]
    rc, _, err = _run(rp.main, [*base[:-1], "0" * 64, "--out", q["tmp"] / "x.jsonl"])
    assert rc == 2 and "refusing to run" in err and not (q["tmp"] / "x.jsonl").exists()
    rc, _, err = _run(rp.main, [*base, "--records", q["records"], "--out", q["tmp"] / "y.jsonl"])
    assert rc == 2 and "memory-QA items only" in err
    rc, _, err = _run(rp.main, ["items", "--manifest", q["fpath"], "--expect-sha256", q["fsha"], "--out", q["tmp"] / "z.jsonl"])
    assert rc == 2 and "--qa-manifest" in err  # neither --records nor --qa-manifest


def test_replay_run_checks_items_against_the_qa_manifest_and_refuses_them_on_the_live_index(qa_world):
    q = qa_world
    items = q["tmp"] / "qa_items.jsonl"
    base = ["--manifest", q["fpath"], "--expect-sha256", q["fsha"]]
    qa_args = ["--qa-manifest", q["qpath"], "--expect-qa-sha256", q["qsha"]]
    assert _run(rp.main, ["items", *base, *qa_args, "--out", items])[0] == 0
    claims_json = q["tmp"] / "claims.json"
    claims_json.write_text("{}")
    run = ["run", *base, "--items", items, "--owner-id", "00000000-0000-4000-8000-00000000000a", "--claims-json", claims_json]
    backend = QABackend()
    rc, so, err = _run(rp.main, [*run, *qa_args, "--out", q["tmp"] / "r.jsonl"], backend_factory=lambda: backend)
    assert rc == 0, err
    assert json.loads(so)["replayed"] == len(q["qa"]["items"])
    rows = rp.load_results(q["tmp"] / "r.jsonl")
    assert {r["qa_manifest_sha256"] for r in rows} == {q["qsha"]} and {r["manifest_sha256"] for r in rows} == {q["fsha"]}
    assert all(r["kind"] == "memory_qa" and r["answer_retrieved"] is True and r["index"] == "evaluation" for r in rows)
    # on the live index the answer cannot be found: a memory-QA item without --qa-manifest is refused before any replay
    rc, _, err = _run(rp.main, [*run, "--out", q["tmp"] / "live.jsonl"], backend_factory=lambda: QABackend())
    assert rc == 2 and "evaluation index" in err and not (q["tmp"] / "live.jsonl").exists()
    # an item edited after the manifest was hashed (its As-of, its question) is refused
    first = json.loads(items.read_text().splitlines()[0])
    for edit in ({"as_of": datetime.fromisoformat(first["as_of"]).replace(year=2027).isoformat()}, {"prompt_message": "another question"}):
        bad = q["tmp"] / "bad.jsonl"
        bad.write_text(json.dumps(first | edit) + "\n")
        rc, _, err = _run(rp.main, [*run[:6], bad, *run[7:], *qa_args, "--out", q["tmp"] / "b.jsonl"], backend_factory=lambda: QABackend())
        assert rc == 2 and "not an item of the verified memory-QA manifest" in err
    # a results file of style items (no qa sha) or of another memory-QA manifest is not resumed
    rc, _, err = _run(rp.main, [*run, "--out", q["tmp"] / "r.jsonl"], backend_factory=lambda: QABackend())
    assert rc == 2  # refused on the live index first
    mixed = q["tmp"] / "mixed.jsonl"
    mixed.write_text(json.dumps({"item_id": "s1", "manifest_sha256": q["fsha"], "reply_text": "r", "evidence_lines": [], "claim_checks": []}) + "\n")
    rc, _, err = _run(rp.main, [*run, *qa_args, "--out", mixed], backend_factory=lambda: QABackend())
    assert rc == 2 and "another memory-QA manifest" in err


# --- the grading sheet ------------------------------------------------------------------------------------------------

def _qa_results(qa_world):
    q = qa_world
    items = q["tmp"] / "qa_items.jsonl"
    base = ["--manifest", q["fpath"], "--expect-sha256", q["fsha"], "--qa-manifest", q["qpath"], "--expect-qa-sha256", q["qsha"]]
    assert _run(rp.main, ["items", *base, "--out", items])[0] == 0
    out = q["tmp"] / "qa_results.jsonl"
    loaded = rp.load_items(items, load_verified(q["fpath"], q["fsha"]).frozen)
    rp.replay_all(loaded, out, backend=QABackend(retrieved=False), manifest_sha256=q["fsha"], qa_manifest_sha256=q["qsha"], log=io.StringIO())
    return out


def test_the_memory_qa_sheet_is_blind_and_its_key_holds_the_rest(qa_world):
    q = qa_world
    results = _qa_results(q)
    sheet, key = q["tmp"] / "mqa_sheet.jsonl", q["tmp"] / "mqa_key.jsonl"
    rc, so, err = _run(grader.main, ["mqa-sheet", "--results", results, "--records", q["records"], "--sheet-out", sheet, "--key-out", key])
    assert rc == 0, err
    report = json.loads(so)
    n = len(q["qa"]["items"])
    assert report["rows"] == n and report["qa_manifest_sha256"] == q["qsha"] and report["manifest_sha256"] == q["fsha"]
    assert report["instrument"].startswith("registered") and report["answer_retrieved"] == 0 and report["answer_reachable"] == n
    rows = [json.loads(x) for x in sheet.read_text().splitlines()]
    keys = [json.loads(x) for x in key.read_text().splitlines()]
    assert all(set(r) == {"row_id", "question", "reference", "reply_text", "label"} for r in rows)
    assert all(r["label"] is None and r["reference"] for r in rows)
    assert not any("mqa:" in json.dumps(r) or "claude" in json.dumps(r) for r in rows)  # no item id, no model
    assert [k["row_id"] for k in keys] == [r["row_id"] for r in rows] and {k["item_id"] for k in keys} == {it["item_id"] for it in q["qa"]["items"]}
    assert [k["item_id"] for k in keys] != sorted(k["item_id"] for k in keys)  # shuffled
    texts = {json.loads(x)["content_hash"]: json.loads(x)["text"] for x in q["records"].read_text().splitlines()}
    by_row = {k["row_id"]: k for k in keys}
    assert all(r["reference"] == [texts[x] for x in by_row[r["row_id"]]["record_ids"]] for r in rows)
    rc, _, err = _run(grader.main, ["mqa-sheet", "--results", results, "--records", q["records"], "--sheet-out", sheet, "--key-out", q["tmp"] / "k2"])
    assert rc == 2  # never overwrites
    style = q["tmp"] / "style.jsonl"
    style.write_text(json.dumps({"item_id": "s1", "manifest_sha256": q["fsha"], "reply_text": "r", "evidence_lines": [], "claim_checks": [],
                                 "prompt_message": "p", "record_ids": ["ab" * 32]}) + "\n")
    rc, _, err = _run(grader.main, ["mqa-sheet", "--results", style, "--records", q["records"], "--sheet-out", q["tmp"] / "s3", "--key-out", q["tmp"] / "k3"])
    assert rc == 2 and "memory-QA" in err and not (q["tmp"] / "s3").exists()
    empty = q["tmp"] / "empty_records.jsonl"
    empty.write_text("")
    rc, _, err = _run(grader.main, ["mqa-sheet", "--results", results, "--records", empty, "--sheet-out", q["tmp"] / "s4", "--key-out", q["tmp"] / "k4"])
    assert rc == 2 and "not in the Records file" in err and "SYNTHETIC" not in err


# --- the boundary: the evaluation index is reachable from the memory-QA replay only ------------------------------------

def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.add(("." * node.level) + node.module)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return out


def test_only_the_replay_imports_the_evaluation_index():
    users = sorted(p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*.py")
                   if p.name != "evaluation.py" and any(m.endswith("evaluation") and "store" in m or m == ".evaluation" for m in _imports(p)))
    assert users == ["eval/replay.py"], users
    assert "evaluation" not in (PACKAGE / "twin" / "serve.py").read_text() and "evaluation" not in (PACKAGE / "twin" / "app.py").read_text()
    ask = (PACKAGE / "twin" / "ask.py").read_text()
    assert "EvaluationDatabase" not in ask and "store.evaluation" not in ask  # AskService has no flag that switches stores


def test_the_memory_qa_cli_paths_that_need_no_database_import_no_driver(qa_world, tmp_path):
    q = qa_world
    code = (
        "import sys, json\n"
        "from splinter.eval import replay, s9_grader, frozen_qa\n"
        f"rc = replay.main(['items', '--manifest', {str(q['fpath'])!r}, '--expect-sha256', {q['fsha']!r}, '--qa-manifest', {str(q['qpath'])!r},"
        f" '--expect-qa-sha256', {q['qsha']!r}, '--out', {str(tmp_path / 'i.jsonl')!r}])\n"
        "assert rc == 0\n"
        "print(json.dumps(sorted(m for m in sys.modules if m.split('.')[0] in ('psycopg', 'psycopg2', 'psycopg_pool'))))\n"
    )
    src = str(PACKAGE.parent)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONPATH": src, "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
