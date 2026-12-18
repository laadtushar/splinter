"""Retrieval comparison harness: units, BM25, RRF, metrics and the smoke dataset.

Uses a hashed bag-of-words embedder, so the default suite needs no model and no bench extra."""

from __future__ import annotations

import json
import zlib

import numpy as np
import pytest

from splinter.eval.retrieval_bench import (
    BM25,
    Item,
    Record,
    build_units,
    evaluate,
    load_manifest,
    rrf,
    score_ranking,
    smoke_dataset,
    tokenize,
)
from splinter.synthetic import generate


class HashEmbedder:
    name = "hash"

    def embed(self, texts, *, query):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, zlib.crc32(w.encode()) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def _records(n=10, words=10):
    return [Record(f"r{i}", "t", "a", " ".join(f"w{i}x{j}" for j in range(words)), i) for i in range(n)]


def test_message_unit_is_one_per_record():
    units = build_units(_records(5), "message")
    assert [u.record_ids for u in units] == [(f"r{i}",) for i in range(5)]


def test_exchange_partitions_records_within_budget():
    recs = _records(10, words=10)  # ~13 tokens each
    units = build_units(recs, "exchange", target_tokens=40)
    flat = [rid for u in units for rid in u.record_ids]
    assert flat == [r.id for r in recs]  # no overlap, no loss, in order
    assert all(len(u.record_ids) <= 3 for u in units)


def test_exchange_splits_on_time_gap():
    recs = [Record(f"r{i}", "t", "a", "hello", i, ts=0 if i < 2 else 100_000) for i in range(4)]
    units = build_units(recs, "exchange", target_tokens=256)
    assert [u.record_ids for u in units] == [("r0", "r1"), ("r2", "r3")]


def test_window_overlaps_and_covers_every_record():
    recs = _records(10, words=10)
    units = build_units(recs, "window", target_tokens=40)
    covered = {rid for u in units for rid in u.record_ids}
    assert covered == {r.id for r in recs}
    assert sum(len(u.record_ids) for u in units) > len(recs)  # overlap


def test_units_never_cross_threads():
    recs = [Record("a1", "ta", "x", "hi", 0), Record("b1", "tb", "x", "hi", 0)]
    assert all(len({r[0] for r in u.record_ids}) == 1 for u in build_units(recs, "window"))


def test_unknown_unit_rejected():
    with pytest.raises(ValueError):
        build_units(_records(2), "paragraph")


def test_bm25_prefers_rare_matching_term():
    bm = BM25(["the cat sat", "the dog sat", "the dog barked loudly"])
    s = bm.scores("barked")
    assert s.index(max(s)) == 2 and s[0] == 0


def test_rrf_matches_hand_computation():
    # doc 1: 1/(60+2) + 1/(60+1); doc 0: 1/(60+1) + 1/(60+3); doc 2: 1/(60+3) + 1/(60+2)
    assert rrf([[0, 1, 2], [1, 2, 0]]) == [1, 0, 2]
    assert rrf([[5], [5]], k=60) == [5]


def test_score_ranking_hand_computed():
    recs = [Record(f"r{i}", "t", "a", "x", i) for i in range(4)]
    units = build_units(recs, "message")
    # relevant r1 and r3; ranking r0, r1, r2, r3
    got = score_ranking(units, frozenset({"r1", "r3"}), units)
    assert got["recall@1"] == 0 and got["recall@5"] == 1.0
    assert got["mrr@10"] == 0.5
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    assert got["ndcg@10"] == pytest.approx(dcg / (1 + 1 / np.log2(3)))


def test_evaluate_finds_exact_text_at_every_unit():
    recs = _records(12, words=6)
    items = [Item(recs[7].text, frozenset({"r7"}))]
    for unit in ("message", "exchange", "window"):
        res = evaluate(recs, items, HashEmbedder(), unit, target_tokens=30)
        assert res["rrf"]["recall@5"] == 1.0, unit
        assert res["bm25"]["mrr@10"] > 0 and res["_meta"]["items"] == 1


def test_evaluate_rejects_items_outside_corpus():
    with pytest.raises(ValueError):
        evaluate(_records(3), [Item("q", frozenset({"nope"}))], HashEmbedder(), "message")


def test_load_manifest_round_trip(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(
        json.dumps(
            {
                "records": [{"id": "r1", "thread": "t", "author": "a", "text": "hi", "order": 0, "extra": 1}],
                "items": [{"query": "q", "relevant": ["r1"]}],
            }
        )
    )
    records, items = load_manifest(path)
    assert records == [Record("r1", "t", "a", "hi", 0)] and items == [Item("q", frozenset({"r1"}))]


def test_smoke_dataset_from_synthetic_corpus(tmp_path):
    manifest = generate(tmp_path, seed=0, messages_per_chat=60)
    records, items = smoke_dataset(manifest)
    ids = {r.id for r in records}
    assert len(records) == len(manifest["messages"]) and len(items) >= 10
    assert all(it.relevant <= ids for it in items)
    # the paraphrases share no full-text identity with the corpus, but the pipeline still runs
    res = evaluate(records, items, HashEmbedder(), "exchange")
    assert 0 <= res["rrf"]["mrr@10"] <= 1
