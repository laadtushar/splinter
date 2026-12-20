"""The pre-T development set that chooses S9's embedding model (preregistration §6 item 11, option (a)): drawn before T,
clear of the frozen set and its exchange neighbours, the frozen items' own shape, deterministic. Synthetic data only."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

import devset_fixtures as w
from splinter.eval import devset
from splinter.eval.frozen import FreezeError, load_verified
from splinter.eval.testset import FrozenTestSet, canonical_bytes, manifest_hash, memory_qa_item, month_of, sample


@pytest.fixture()
def world(tmp_path):
    cands = w.candidates()
    fpath, fsha = w.write_frozen(tmp_path, w.frozen_manifest(cands))
    return cands, load_verified(fpath, fsha)


def _dev(world, *, seed=11, size=60, queries=None):
    cands, freeze = world
    s = devset.sample_anchors(cands, freeze, seed=seed, size=size)
    return s, devset.build_dev_manifest(s, w.dev_queries(cands) if queries is None else queries)


# --- disjoint from the frozen set and from T --------------------------------------------------------------------

def test_a_dev_set_never_holds_a_blocked_record_or_neighbour(world):
    cands, freeze = world
    s, dev = _dev(world, size=10_000)  # every Record that qualifies
    used = {x for it in dev.manifest["items"] for x in it["record_ids"] + it["context_ids"]}
    assert used and not any(freeze.frozen.blocks(x) for x in used)
    # x0, x1: pre-T neighbours of the test item x2; z0: named by a style item; z1, z2: z0's exchange mates, which the
    # manifest does not list (no context_ids) but which share an exchange with a blocked Record
    for name in ("x0", "x1", "z0", "z1", "z2"):
        assert w.rid(name) not in used
    assert not freeze.frozen.blocks(w.rid("z1"))  # the manifest alone would have let it through
    assert dev.manifest["excluded"]["blocked"] == 3 and dev.manifest["excluded"]["exchange_blocked"] == 2


def test_dev_items_fall_strictly_before_t(world):
    cands, freeze = world
    by = {c.content_hash: c for c in cands}
    s, dev = _dev(world, size=10_000)
    for it in dev.manifest["items"]:
        assert all(month_of(by[x]) < w.T for x in it["record_ids"] + it["context_ids"])
        assert datetime.fromisoformat(it["as_of"]) < w.T_START
    used = {x for it in dev.manifest["items"] for x in it["record_ids"]}
    assert w.rid("at_t") not in used  # dated at T's first instant
    assert w.rid("y0") not in used  # before T, but its exchange runs past T
    assert dev.manifest["excluded"]["exchange_at_or_after_t"] == 1
    assert dev.manifest["t"] == freeze.manifest["t"] == w.T


def test_without_a_recorded_t_no_dev_set_is_drawn(world, tmp_path):
    cands, freeze = world
    no_t = {k: v for k, v in freeze.manifest.items() if k != "t"}
    with pytest.raises(FreezeError, match="cutoff T"):
        devset.sample_anchors(cands, replace(freeze, manifest=no_t), seed=1)


# --- same shape as the frozen items ------------------------------------------------------------------------------

def test_dev_items_are_frozen_memory_qa_items_from_the_freeze_samplers_strata(world):
    cands, freeze = world
    s, dev = _dev(world)
    shape = set(memory_qa_item(("a", "b", "c"), "r", [], item_id="i", query="q", as_of="2026-01-01"))
    frozen_qa = [it for it in freeze.manifest["items"] if it["kind"] == "memory_qa"]
    assert all(set(it) == shape for it in dev.manifest["items"]) and all(set(it) == shape for it in frozen_qa)
    assert all(it["kind"] == "memory_qa" and len(it["record_ids"]) == 1 for it in dev.manifest["items"])
    pool = devset.dev_pool(cands, freeze.frozen, w.T, min_tokens=3).pool
    assert s.picked == sample(pool, total=60, floor=5, seed=11).picked  # the freeze builder's own sampler, floor 5 from the manifest
    assert (dev.manifest["floor"], dev.manifest["min_tokens"]) == (freeze.manifest["floor"], freeze.manifest["min_tokens"])
    mix = dev.manifest["strata_mix"]["relationship_class"]
    assert sum(mix["dev"].values()) == len(dev.manifest["items"]) and mix["frozen"] == {"friend": 42}


def test_an_anchor_without_a_question_is_left_out_and_counted(world):
    cands, _ = world
    q = w.dev_queries(cands)
    s, full = _dev(world)
    first = s.anchors()[0][1]
    q.pop(first)
    q["not-an-anchor"] = "who knows"
    _, dev = _dev(world, queries=q)
    assert len(dev.manifest["items"]) == len(full.manifest["items"]) - 1 and dev.manifest["no_query"] == 1
    assert dev.manifest["queries_not_anchors"] >= 1 and first not in {it["record_ids"][0] for it in dev.manifest["items"]}
    with pytest.raises(ValueError, match="no dev anchor has a question"):
        _dev(world, queries={})


# --- deterministic, recorded ----------------------------------------------------------------------------------------

def test_the_dev_set_is_deterministic_for_a_seed_and_records_it(world):
    cands, freeze = world
    _, a = _dev(world, seed=5, size=30)
    shuffled = list(cands)
    random.Random(0).shuffle(shuffled)
    b = devset.build_dev_manifest(devset.sample_anchors(shuffled, freeze, seed=5, size=30), w.dev_queries(cands))
    assert canonical_bytes(a.manifest) == canonical_bytes(b.manifest) and a.sha256 == b.sha256 == manifest_hash(a.manifest)
    _, c = _dev(world, seed=6, size=30)
    assert c.sha256 != a.sha256 and c.manifest["items"] != a.manifest["items"]
    m = a.manifest
    assert (m["seed"], m["frozen_manifest_sha256"], m["t"], m["kind"]) == (5, freeze.sha256, w.T, devset.DEV_KIND)


def test_default_size_is_the_registered_memory_qa_precision_target():
    assert devset.DEFAULT_SIZE == 320  # 245 x 1.3 = 319 (preregistration §3 and §4), rounded up


# --- verification for the selecting run ------------------------------------------------------------------------------

def test_load_verified_dev_fails_closed(world, tmp_path):
    cands, freeze = world
    _, dev = _dev(world)
    p = tmp_path / "dev.json"
    p.write_bytes(canonical_bytes(dev.manifest))
    assert devset.load_verified_dev(p, dev.sha256, freeze).sha256 == dev.sha256
    with pytest.raises(FreezeError, match="no dev manifest"):
        devset.load_verified_dev(None, dev.sha256, freeze)
    with pytest.raises(FreezeError, match="sha256"):
        devset.load_verified_dev(p, None, freeze)
    with pytest.raises(FreezeError, match="refusing to run"):
        devset.load_verified_dev(p, "0" * 64, freeze)

    def tampered(edit):
        m = json.loads(json.dumps(dev.manifest))
        edit(m)
        q = tmp_path / f"t{manifest_hash(m)[:8]}.json"
        q.write_bytes(canonical_bytes(m))
        return q, manifest_hash(m)

    other = replace(freeze, sha256="1" * 64)
    with pytest.raises(FreezeError, match="another frozen manifest"):
        devset.load_verified_dev(p, dev.sha256, other)
    test_item = next(iter(freeze.frozen.ids))
    for edit in (lambda m: m["items"][0].__setitem__("record_ids", [test_item]),
                 lambda m: m["items"][0].__setitem__("context_ids", [w.rid("x0")]),
                 lambda m: m["items"][0].__setitem__("record_ids", [w.rid("z0")])):
        with pytest.raises(FreezeError, match="blocked by the frozen manifest"):
            devset.load_verified_dev(*tampered(edit), freeze)
    with pytest.raises(FreezeError, match="at or after T"):  # As-of one microsecond into T sees T's first instant
        devset.load_verified_dev(*tampered(lambda m: m["items"][0].__setitem__("as_of", "2026-07-01T00:00:00.000001")), freeze)
    # As-of exactly at T sees only what is strictly before T: the As-of of an exchange that ends in T's last pre-T microsecond
    assert devset.load_verified_dev(*tampered(lambda m: m["items"][0].__setitem__("as_of", "2026-07-01T00:00:00")), freeze)
    with pytest.raises(FreezeError, match="T differs"):
        devset.load_verified_dev(*tampered(lambda m: m.__setitem__("t", "2026-08")), freeze)


def test_check_disjoint_uses_blocks_not_only_test_items(world):
    _, freeze = world
    neighbour = next(iter(freeze.frozen.context_ids))
    assert isinstance(freeze.frozen, FrozenTestSet) and not freeze.frozen.contains(neighbour)
    m = {"items": [{"kind": "memory_qa", "item_id": "d1", "query": "q", "record_ids": [neighbour], "context_ids": [],
                    "as_of": "2026-01-01T00:00:00"}]}
    with pytest.raises(FreezeError, match="d1"):
        devset.check_disjoint(m, freeze)


# --- CLI -------------------------------------------------------------------------------------------------------------

def test_the_cli_draws_anchors_then_builds_a_manifest_outside_the_repo(tmp_path, capsys):
    cands = w.candidates()
    fpath, fsha = w.write_frozen(tmp_path, w.frozen_manifest(cands))
    records = w.write_records(tmp_path, cands)
    out = tmp_path / "private"
    base = ["--records", str(records), "--manifest", str(fpath), "--expect-sha256", fsha, "--seed", "3", "--size", "40"]
    assert devset.main(["anchors", *base, "--out", str(out / "anchors.jsonl")]) == 0
    anchors = [json.loads(ln) for ln in (out / "anchors.jsonl").read_text().splitlines()]
    assert anchors and all(set(a) == {"record_id", "relationship_class", "channel", "style_pool"} for a in anchors)  # no text
    capsys.readouterr()
    qpath = out / "queries.jsonl"
    qs = w.dev_queries(cands)
    qpath.write_text("".join(json.dumps({"record_id": a["record_id"], "query": qs[a["record_id"]]}) + "\n" for a in anchors))
    assert devset.main(["build", *base, "--queries", str(qpath), "--out", str(out / "dev.json")]) == 0
    printed = json.loads(capsys.readouterr().out)
    data = (out / "dev.json").read_bytes()
    assert printed["dev_manifest_sha256"] == manifest_hash(json.loads(data)) and printed["frozen_manifest_sha256"] == fsha
    assert {it["record_ids"][0] for it in json.loads(data)["items"]} == {a["record_id"] for a in anchors}
    assert devset.main(["build", *base, "--queries", str(qpath), "--out", str(out / "dev.json")]) == 2  # never overwritten
    repo = Path(devset.__file__).resolve().parents[4]
    assert devset.main(["anchors", *base, "--out", str(repo / "dev-out" / "a.jsonl")]) == 2
    assert not (repo / "dev-out").exists()
    assert devset.main(["anchors", *base[:5], "0" * 64, *base[6:], "--out", str(out / "b.jsonl")]) == 2  # wrong frozen sha
