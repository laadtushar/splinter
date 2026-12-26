"""S9 acceptance 1: the 3 x 3 bench lists all nine cells with paired CIs and picks a winner by the rule written before
the run. The winner is chosen on the pre-T dev set only, proven disjoint from a verified frozen manifest; the frozen-set
run is descriptive (preregistration §6 item 11, option (a)). Fake embedders (no model download), synthetic data only."""

from __future__ import annotations

import json
import zlib

import numpy as np
import pytest

import devset_fixtures as w
from splinter.eval import retrieval_select as rs
from splinter.eval.frozen import FreezeError, load_verified
from splinter.eval.retrieval_bench import HYBRID, Item, Record, evaluate, item_scores, run, smoke_dataset, tokenize
from splinter.eval.testset import canonical_bytes, manifest_hash
from splinter.synthetic import generate

QWEN, BGE, E5 = rs.S9_MODELS


class BowEmbedder:
    """Hashed bag of words: a model that finds lexical paraphrases (a 'good' model here)."""

    def __init__(self, name, dim=256):
        self.name, self.dim, self.calls = name, dim, 0

    def embed(self, texts, *, query):
        self.calls += 1
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, zlib.crc32((self.name + w).encode()) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


class NoiseEmbedder(BowEmbedder):
    """Random vectors per text: a model that knows nothing (a 'bad' model)."""

    def embed(self, texts, *, query):
        rows = [np.random.default_rng(zlib.crc32((self.name + t).encode())).standard_normal(self.dim) for t in texts]
        m = np.asarray(rows, dtype=np.float32)
        return m / np.linalg.norm(m, axis=1, keepdims=True)


def factory(kinds):
    return lambda name: kinds.get(name, BowEmbedder)(name)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    records, items = smoke_dataset(generate(tmp_path_factory.mktemp("syn"), seed=3, messages_per_chat=25))
    return records, items


def frozen_files(tmp_path, records, items, *, extra_manifest_items=()):
    manifest = {"version": 2, "t": "2026-01", "seed": 1, "items": [
        {"kind": "memory_qa", "item_id": f"q{n}", "query": it.query, "record_ids": sorted(it.relevant), "context_ids": []}
        for n, it in enumerate(items)] + list(extra_manifest_items)}
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps(manifest), encoding="utf-8")
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"id": r.id, "thread": r.thread, "author": r.author, "text": r.text, "order": r.order}) + "\n"
                              for r in records), encoding="utf-8")
    return m, manifest_hash(manifest), corpus


# --- fail closed -----------------------------------------------------------------------------------------------

def test_no_manifest_no_sha_or_a_wrong_sha_refuses_to_run(tmp_path, synthetic):
    m, sha, corpus = frozen_files(tmp_path, *synthetic)
    with pytest.raises(FreezeError, match="no frozen manifest"):
        rs.frozen_inputs(None, sha, corpus)
    with pytest.raises(FreezeError, match="sha256"):
        rs.frozen_inputs(m, None, corpus)
    with pytest.raises(FreezeError, match="refusing to run"):
        rs.frozen_inputs(m, "0" * 64, corpus)
    m.write_text("not json")
    with pytest.raises(FreezeError, match="cannot be read"):
        rs.frozen_inputs(m, sha, corpus)


def test_a_verified_manifest_loads_its_query_items(tmp_path, synthetic):
    records, items = synthetic
    m, sha, corpus = frozen_files(tmp_path, records, items)
    inputs = rs.frozen_inputs(m, sha, corpus)
    assert not inputs.smoke and inputs.manifest_sha256 == sha
    assert [i.query for i in inputs.items] == [i.query for i in items] and inputs.item_ids[0] == "q0"
    assert load_verified(m, sha).frozen.contains(sorted(items[0].relevant)[0])


def test_an_items_file_naming_a_record_outside_the_manifest_is_refused(tmp_path, synthetic):
    records, items = synthetic
    m, sha, corpus = frozen_files(tmp_path, records, items[:3])
    outside = next(r.id for r in records if not any(r.id in it.relevant for it in items[:3]))
    bad = tmp_path / "items.jsonl"
    bad.write_text(json.dumps({"item_id": "x", "query": "q", "relevant": [outside]}) + "\n")
    with pytest.raises(FreezeError, match="not a test item"):
        rs.frozen_inputs(m, sha, corpus, bad)
    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps({"item_id": "x", "query": "q", "relevant": sorted(items[0].relevant)}) + "\n")
    assert rs.frozen_inputs(m, sha, corpus, good).item_ids == ["x"]


def test_a_manifest_without_query_items_and_no_items_file_is_refused(tmp_path, synthetic):
    records, _ = synthetic
    manifest = {"items": [{"kind": "style_pairwise", "record_ids": [records[0].id], "context_ids": []}]}
    m = tmp_path / "m.json"
    m.write_text(json.dumps(manifest))
    corpus = frozen_files(tmp_path, records, [])[2]
    with pytest.raises(FreezeError, match="no retrieval items"):
        rs.frozen_inputs(m, manifest_hash(manifest), corpus)


def test_the_smoke_dataset_runs_only_stamped_not_a_result(tmp_path):
    inputs = rs.smoke_inputs(messages_per_chat=12)
    report = rs.select(inputs, embedder_factory=factory({}), resamples=200)
    assert report["status"].startswith("NOT A RESULT") and report["dataset"] == "smoke"
    assert report["frozen_manifest_sha256"] is None and report["dev_manifest_sha256"] is None
    assert "NOT A RESULT" in rs.markdown(report).splitlines()[0]
    for forged in (rs.BenchInputs(inputs.records, inputs.items, inputs.item_ids, None, "dev"),  # a "result" without manifests
                   rs.BenchInputs(inputs.records, inputs.items, inputs.item_ids, "a" * 64, "dev"),  # no dev manifest
                   rs.BenchInputs(inputs.records, inputs.items, inputs.item_ids, "a" * 64, "smoke")):
        with pytest.raises(FreezeError):
            rs.select(forged, embedder_factory=factory({}), resamples=10)


def test_the_frozen_set_never_selects(tmp_path, synthetic):
    m, sha, corpus = frozen_files(tmp_path, *synthetic)
    with pytest.raises(FreezeError, match="never chooses"):
        rs.select(rs.frozen_inputs(m, sha, corpus), embedder_factory=factory({}), resamples=10)


def test_the_cli_refuses_without_a_manifest_and_before_loading_any_model(tmp_path, capsys, synthetic):
    called = []
    out = tmp_path / "private"
    _, _, corpus = frozen_files(tmp_path, *synthetic)
    rc = rs.main(["select", "--corpus", str(corpus), "--out", str(out)], embedder_factory=lambda n: called.append(n))
    assert rc == 2 and "no frozen manifest" in capsys.readouterr().err and called == [] and not out.exists()
    m, sha, _ = frozen_files(tmp_path, *synthetic)
    rc = rs.main(["select", "--manifest", str(m), "--expect-sha256", sha, "--corpus", str(corpus), "--out", str(out)],
                 embedder_factory=lambda n: called.append(n))
    assert rc == 2 and "no dev manifest" in capsys.readouterr().err and called == [] and not out.exists()
    rc = rs.main(["describe-frozen", "--manifest", str(m), "--expect-sha256", sha, "--corpus", str(corpus), "--out", str(out)],
                 embedder_factory=lambda n: called.append(n))
    assert rc == 2 and "--selection-report" in capsys.readouterr().err and called == [] and not out.exists()


# --- the dev set: disjoint from the frozen set, before T -------------------------------------------------------

@pytest.fixture()
def world(tmp_path):
    return w.build_world(tmp_path)


def test_dev_inputs_load_the_dev_items_over_the_pre_t_corpus(world):
    cands, fpath, fsha, dpath, dsha, dev, corpus = world
    inputs = rs.dev_inputs(fpath, fsha, dpath, dsha, corpus)
    assert inputs.dataset == "dev" and (inputs.manifest_sha256, inputs.dev_manifest_sha256) == (fsha, dsha)
    assert inputs.item_ids == [it["item_id"] for it in dev["items"]]
    pre_t_clear = {c.content_hash for c in cands if c.event_date < w.T_START} - {w.rid(n) for n in ("x0", "x1", "z0")}
    assert {r.id for r in inputs.records} == pre_t_clear  # z1, z2, y0 and the Vault message stay in the index; blocked ones go
    assert inputs.corpus_dropped == {"at_or_after_t": len(cands) - len(pre_t_clear) - 3, "blocked": 3}


def test_the_dev_corpus_needs_dates_and_cuts_by_ts_at_ts_first_instant_in_utc(world, tmp_path):
    cands, fpath, fsha, dpath, dsha, _, _ = world
    by_ts = rs.dev_inputs(fpath, fsha, dpath, dsha, w.write_corpus(tmp_path, cands, dates="ts"))
    ids = {r.id for r in by_ts.records}
    assert ids == {r.id for r in rs.dev_inputs(fpath, fsha, dpath, dsha, w.write_corpus(tmp_path, cands)).records}
    assert w.rid("at_t") not in ids and all(c.event_date < w.T_START for c in cands if c.content_hash in ids)
    with pytest.raises(rs.InputError, match="event_date or ts"):
        rs.dev_inputs(fpath, fsha, dpath, dsha, w.write_corpus(tmp_path, cands, dates="none"))


def test_the_run_fails_closed_on_overlap(world, tmp_path, capsys):
    cands, fpath, fsha, dpath, dsha, dev, corpus = world
    test_item = sorted(load_verified(fpath, fsha).frozen.ids)[0]
    for field, ids in (("record_ids", [test_item]), ("context_ids", [w.rid("x1")]), ("record_ids", [w.rid("z0")])):
        bad = json.loads(json.dumps(dev))
        bad["items"][0][field] = ids
        p = tmp_path / f"bad-{field}-{ids[0][:6]}.json"
        p.write_bytes(canonical_bytes(bad))
        with pytest.raises(FreezeError, match="blocked by the frozen manifest"):
            rs.dev_inputs(fpath, fsha, p, manifest_hash(bad), corpus)
        called = []
        rc = rs.main(["select", "--manifest", str(fpath), "--expect-sha256", fsha, "--dev-manifest", str(p),
                      "--expect-dev-sha256", manifest_hash(bad), "--corpus", str(corpus), "--out", str(tmp_path / "o")],
                     embedder_factory=lambda n: called.append(n))
        assert rc == 2 and "refusing to run" in capsys.readouterr().err and called == [] and not (tmp_path / "o").exists()
    other = json.loads((fpath).read_text())
    other["seed"] = 99  # another frozen manifest: the dev set was not drawn beside it
    op = tmp_path / "other.json"
    op.write_bytes(canonical_bytes(other))
    with pytest.raises(FreezeError, match="another frozen manifest"):
        rs.dev_inputs(op, manifest_hash(other), dpath, dsha, corpus)


def test_the_winner_comes_from_the_dev_run_even_when_the_frozen_run_ranks_differently(world, tmp_path):
    cands, fpath, fsha, dpath, dsha, dev, corpus = world
    kinds = {QWEN: lambda n: w.SynonymEmbedder(n, "dev"), BGE: lambda n: w.SynonymEmbedder(n, "frz"), E5: NoiseEmbedder}
    f = lambda name: kinds[name](name)  # noqa: E731
    selection = rs.select(rs.dev_inputs(fpath, fsha, dpath, dsha, corpus), embedder_factory=f, resamples=400)
    assert selection["decision"]["winner"]["model"] == QWEN and selection["selected_on"] == "dev"
    j, _ = rs.write_report(selection, tmp_path / "sel")
    sel, sel_sha = rs.load_selection(j)
    frozen = rs.describe_frozen(rs.frozen_inputs(fpath, fsha, corpus), sel, sel_sha, embedder_factory=f, resamples=400)
    assert rs._split(frozen["ranking"]["leader"])[0] == BGE  # the frozen set would have picked another model
    assert not any(rs._split(c)[0] == QWEN for c in frozen["ranking"]["tied_with_leader"])  # clearly, not by a tie
    assert frozen["decision"] is None and frozen["selection"]["winner"]["model"] == QWEN and frozen["status"] == rs.DESCRIPTIVE
    assert frozen["selection"]["selection_report_sha256"] == sel_sha and frozen["dev_manifest_sha256"] == dsha


def test_the_selection_report_carries_both_hashes_and_stamps_the_winner(world, tmp_path):
    cands, fpath, fsha, dpath, dsha, dev, corpus = world
    report = rs.select(rs.dev_inputs(fpath, fsha, dpath, dsha, corpus), embedder_factory=factory({}), resamples=200)
    assert (report["frozen_manifest_sha256"], report["dev_manifest_sha256"]) == (fsha, dsha) and "manifest_sha256" not in report
    assert report["decision"]["winner"]["dev_manifest_sha256"] == dsha and report["decision"]["winner"]["selected_on"] == "dev"
    assert report["corpus_dropped"]["blocked"] == 3
    j, md = rs.write_report(report, tmp_path / "out")
    assert j.name == rs.JSON_NAME and json.loads(j.read_text())["dev_manifest_sha256"] == dsha
    text = md.read_text()
    assert "chosen on the pre-T development set" in text.splitlines()[0]
    winner_line = next(ln for ln in text.splitlines() if ln.startswith("Winner"))
    assert dsha in winner_line and fsha not in winner_line and fsha in text


def test_describe_frozen_needs_a_dev_selection_on_the_same_frozen_manifest(world, tmp_path, capsys):
    cands, fpath, fsha, dpath, dsha, dev, corpus = world
    frozen_in = rs.frozen_inputs(fpath, fsha, corpus)
    smoke = rs.select(rs.smoke_inputs(messages_per_chat=12), embedder_factory=factory({}), resamples=50)
    with pytest.raises(FreezeError, match="choose first"):
        rs.describe_frozen(frozen_in, smoke, "0" * 64, embedder_factory=factory({}), resamples=50)
    sel = rs.select(rs.dev_inputs(fpath, fsha, dpath, dsha, corpus), embedder_factory=factory({}), resamples=50)
    with pytest.raises(FreezeError, match="another frozen manifest"):
        rs.describe_frozen(frozen_in, dict(sel, frozen_manifest_sha256="b" * 64), "0" * 64, embedder_factory=factory({}), resamples=50)
    with pytest.raises(FreezeError, match="frozen test set only"):
        rs.describe_frozen(rs.dev_inputs(fpath, fsha, dpath, dsha, corpus), sel, "0" * 64, embedder_factory=factory({}), resamples=50)
    report = rs.describe_frozen(frozen_in, sel, "c" * 64, embedder_factory=factory({}), resamples=50)
    j, md = rs.write_report(report, tmp_path / "frozen-out")
    assert j.name == rs.FROZEN_JSON_NAME and md.name == rs.FROZEN_MD_NAME
    text = md.read_text()
    assert rs.DESCRIPTIVE in text.splitlines()[0] and "Winner" not in text and "This run chose nothing" in text
    assert dsha in text and fsha in text and "embed_model" not in json.loads(j.read_text())["ranking"]


# --- the nine cells and their intervals ------------------------------------------------------------------------

def test_hybrid_unit_ranks_exchanges_from_message_keywords_and_exchange_vectors():
    recs = [Record(f"r{i}", "t", "a", f"filler words number {i} " + ("zebra picnic" if i == 7 else "nothing here"), i) for i in range(12)]
    items = [Item("zebra picnic", frozenset({"r7"}))]
    scores, n_units = item_scores(recs, items, BowEmbedder("x"), HYBRID, target_tokens=20)
    exchange_units = item_scores(recs, items, BowEmbedder("x"), "exchange", target_tokens=20)[1]
    assert n_units == exchange_units < len(recs)  # scored over exchanges
    assert scores["bm25"][0]["recall@1"] == 1.0 and scores["rrf"][0]["mrr@10"] == 1.0


def test_evaluate_is_the_mean_of_item_scores(synthetic):
    records, items = synthetic
    per_item, _ = item_scores(records, items, BowEmbedder("x"), "exchange")
    means = evaluate(records, items, BowEmbedder("x"), "exchange")
    assert means["rrf"]["recall@10"] == round(sum(r["recall@10"] for r in per_item["rrf"]) / len(items), 4)


def test_run_embeds_exchange_texts_once_for_the_exchange_and_hybrid_cells(synthetic):
    records, items = synthetic
    made = {}

    def f(name):
        made[name] = BowEmbedder(name)
        return made[name]

    rows = run(records, items, [BGE], ["exchange", HYBRID], embedder_factory=f, per_item=True)
    assert [r["unit"] for r in rows] == ["exchange", HYBRID] and len(rows[0]["per_item"]["rrf"]) == len(items)
    assert made[BGE].calls == 2  # passages once and queries once, shared by both cells


def test_report_lists_nine_cells_with_paired_intervals_and_provenance(world):
    cands, fpath, fsha, dpath, dsha, dev, corpus = world
    report = rs.select(rs.dev_inputs(fpath, fsha, dpath, dsha, corpus), embedder_factory=factory({}), revisions={BGE: "abc123"},
                       seed=7, resamples=300, code_version="deadbeef0000")
    assert report["status"] == "result" and report["frozen_manifest_sha256"] == fsha and report["dev_manifest_sha256"] == dsha
    assert {(c["model"], c["unit"]) for c in report["cells"]} == {(m_, u) for m_ in rs.S9_MODELS for u in rs.S9_UNITS}
    for c in report["cells"]:
        for metric in rs.METRICS:
            lo, hi = c["ci"][metric]
            assert lo <= c["means"][metric] <= hi
    assert len(report["paired"]) == 36 * len(rs.METRICS)  # every pair of the nine cells, every metric
    assert (report["seed"], report["resamples"], report["code_version"]) == (7, 300, "deadbeef0000")
    assert {m_["name"]: m_["revision"] for m_ in report["models"]}[BGE] == "abc123"
    assert report["self_hosted_only"] is True and report["rule"] == rs.WINNER_RULE


def test_the_bootstrap_is_paired_and_reproducible():
    rng = np.random.default_rng(0)
    a = rng.random(80).round(2).tolist()
    same = rs.paired_stats({"A|u": {"recall@10": a, "mrr@10": a}, "B|u": {"recall@10": list(a), "mrr@10": list(a)}}, seed=1, resamples=500)
    assert all(p["ci"] == [0.0, 0.0] for p in same[1])  # identical cells: every paired difference is exactly 0
    shifted = [x + 0.1 for x in a]
    s1 = rs.paired_stats({"A|u": {"recall@10": shifted, "mrr@10": a}, "B|u": {"recall@10": a, "mrr@10": a}}, seed=1, resamples=500)
    s2 = rs.paired_stats({"A|u": {"recall@10": shifted, "mrr@10": a}, "B|u": {"recall@10": a, "mrr@10": a}}, seed=1, resamples=500)
    assert s1 == s2
    diff = next(p for p in s1[1] if p["metric"] == "recall@10")
    assert diff["ci"][0] == pytest.approx(0.1) and diff["ci"][1] == pytest.approx(0.1)  # paired: a constant shift has no spread


# --- the winner rule -------------------------------------------------------------------------------------------

def _summary(means):
    per = {k: {"recall@5": v, "recall@10": v, "mrr@10": v} for k, v in means.items()}
    return rs.paired_stats(per, seed=3, resamples=400)


def test_a_clear_winner_wins_whatever_the_preference_order():
    n = 60
    good, bad = [1.0] * 50 + [0.0] * 10, [1.0] * 20 + [0.0] * 40
    cells = {rs.cell_key(m, u): (good if (m, u) == (QWEN, "message") else bad) for m in rs.S9_MODELS for u in rs.S9_UNITS}
    assert all(len(v) == n for v in cells.values())
    d = rs.choose_winner(*_summary(cells))
    assert d["leader"] == rs.cell_key(QWEN, "message") and d["tied_with_leader"] == [rs.cell_key(QWEN, "message")]
    assert d["winner"] == {"model": QWEN, "unit": "message"} and d["unit_change_needed"] is True


def test_a_tie_goes_to_the_deployed_unit_then_bge_m3():
    rng = np.random.default_rng(5)
    base = (rng.random(60) < 0.7).astype(float).tolist()
    flip = list(base)
    flip[0], flip[1] = 1.0 - flip[0], 1.0  # nearly the same scores: the paired interval straddles 0
    cells = {rs.cell_key(m, u): (flip if m == QWEN else base) for m in rs.S9_MODELS for u in rs.S9_UNITS}
    summary, pairs = _summary(cells)
    d = rs.choose_winner(summary, pairs)
    assert len(d["tied_with_leader"]) == 9
    assert d["winner"] == {"model": BGE, "unit": HYBRID} and d["embed_model"] == BGE and d["unit_change_needed"] is False


def test_end_to_end_a_good_model_beats_two_noise_models():
    report = rs.select(rs.smoke_inputs(messages_per_chat=25, seed=3), embedder_factory=factory({BGE: NoiseEmbedder, E5: NoiseEmbedder}),
                       resamples=500)
    dense = {(c["model"], c["unit"]): c["systems"]["dense"]["recall@10"] for c in report["cells"]}
    assert dense[(QWEN, "message")] > dense[(BGE, "message")]  # few exchanges in a small corpus: compare messages
    assert report["decision"]["winner"]["model"] in rs.S9_MODELS


# --- output ----------------------------------------------------------------------------------------------------

def test_the_report_is_written_outside_the_public_repo_only_and_never_overwritten(tmp_path, synthetic):
    from pathlib import Path

    from splinter.private_files import PublicRepoError

    report = rs.select(rs.smoke_inputs(messages_per_chat=12), embedder_factory=factory({}), resamples=100)
    repo = Path(rs.__file__).resolve().parents[4]
    with pytest.raises(PublicRepoError):
        rs.write_report(report, repo / "selection-out")
    assert not (repo / "selection-out").exists()
    j, md = rs.write_report(report, tmp_path / "private")
    loaded = json.loads(j.read_text())
    assert loaded["decision"] == report["decision"]
    table = [ln for ln in md.read_text().splitlines() if ln.startswith("| ") and "Model" not in ln]
    assert len(table) == 9
    with pytest.raises(FileExistsError):
        rs.write_report(report, tmp_path / "private")


def test_the_cli_selects_on_the_dev_set_then_describes_the_frozen_set(world, tmp_path, capsys):
    cands, fpath, fsha, dpath, dsha, dev, corpus = world
    frozen_args = ["--manifest", str(fpath), "--expect-sha256", fsha, "--corpus", str(corpus), "--resamples", "200"]
    rc = rs.main(["select", *frozen_args, "--dev-manifest", str(dpath), "--expect-dev-sha256", dsha, "--out", str(tmp_path / "sel"),
                  "--revision", f"{BGE}=abc123"], embedder_factory=factory({}))
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "result" and printed["dev_manifest_sha256"] == dsha and printed["frozen_manifest_sha256"] == fsha
    assert printed["winner"]["dev_manifest_sha256"] == dsha and (tmp_path / "sel" / rs.JSON_NAME).exists()
    rc = rs.main(["describe-frozen", *frozen_args, "--selection-report", str(tmp_path / "sel" / rs.JSON_NAME),
                  "--out", str(tmp_path / "frozen")], embedder_factory=factory({}))
    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == rs.DESCRIPTIVE and "winner" not in printed and printed["dev_manifest_sha256"] == dsha
    described = json.loads((tmp_path / "frozen" / rs.FROZEN_JSON_NAME).read_text())
    assert {m_["name"]: m_["revision"] for m_ in described["models"]}[BGE] == "abc123"  # the selection's pins carried over
    assert not (tmp_path / "frozen" / rs.JSON_NAME).exists()
