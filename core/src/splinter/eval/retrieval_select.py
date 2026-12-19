"""S9 retrieval model selection: 3 embedding models x 3 units on the frozen test set, paired CIs, a winner by a
rule fixed before the run (spec #65 S9, acceptance 1; preregistration §5 lists the retrieval comparison as
exploratory).

  python -m splinter.eval.retrieval_select --manifest manifest.json --expect-sha256 <published sha256> \
      --corpus records.jsonl [--items retrieval_items.jsonl] --out <private dir> [--threads 4]
  python -m splinter.eval.retrieval_select --smoke-not-a-result --out <dir>     (synthetic wiring check, stamped NOT A RESULT)

Inputs (all private, never in this repository):
* `--manifest` + `--expect-sha256`: the frozen manifest and the sha256 the freeze addendum published
  (`frozen.load_verified`; anything else refuses to run).
* `--corpus`: JSON Lines of Records as `retrieval_bench.Record` ({id, thread, author, text, order, ts?}), the
  evaluation index (post-T Records included, preregistration §3 point 4).
* Items: manifest items that carry a `query` (memory-QA items: {kind, query, record_ids, ...}; `record_ids` are the
  relevant Records), or `--items` JSON Lines {item_id, query, relevant: [ids]} whose every relevant id is a test
  item of the manifest. An item that names a Record outside the manifest refuses the run.

Cells: models `S9_MODELS` x units `S9_UNITS` (message only, exchange only, message keyword + exchange embedding).
Each cell is scored by `retrieval_bench.run` (per item) for the fused system (`rrf`, what the live Twin uses);
dense and BM25 means are reported too. Metrics: recall@5, recall@10, MRR@10.

Paired intervals: one percentile bootstrap over items. The same `resamples` vectors of item indices (drawn once,
seeded) are applied to every cell, so a difference between two cells is paired item by item. Reported: each
cell's mean with its 95% interval, and for every pair of cells and metric the mean difference with its 95%
interval. Neither `intervals.py` nor the preregistration fixes a method for this comparison (`intervals.py` is
for clustered proportions, H2a and H2b), hence the bootstrap.

The rule (`WINNER_RULE`, written before any frozen run, also in RESEARCH_LOG 2026-12-19 S9):
  1. Primary metric recall@10 of the fused system (the Twin shows the generator 8 exchanges, `ask.RETRIEVE_K`).
  2. The leader is the cell with the highest mean primary metric (ties: higher MRR@10, then the order in 3).
  3. A cell is tied with the leader when the 95% paired interval of (leader - cell) on the primary metric
     includes 0 (its lower end is <= 0). Among the leader and the cells tied with it, the winner is the first in
     unit order (message keyword + exchange embedding, exchange, message: the deployed design first, and message
     embeddings cost the most of the 500 MB database, spec §12 item 2), then model order (bge-m3,
     multilingual-e5-large-instruct, Qwen3-Embedding-0.6B: cheapest to serve first,
     `docs/research/embedding-cpu-benchmark.md`, which says to pick bge-m3 if quality ties).
  4. The winner's model becomes `OwnerConfig.embed_model` (`[embedding] model`). A winning unit other than the
     deployed one (the hybrid) needs a store change, not only config: the report says so.

All three models are self-hosted. No API embedding model is a candidate (spec S9 acceptance 4, Open question 7).
Outputs `retrieval_selection.json` and `retrieval_selection.md` in `--out`, which must be outside the public repo.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..feedback.export import PublicRepoError, code_version_now, refuse_public_repo
from .frozen import FreezeError, load_verified
from .retrieval_bench import HYBRID, Item, Record, run, smoke_dataset

S9_MODELS = ("Qwen/Qwen3-Embedding-0.6B", "BAAI/bge-m3", "intfloat/multilingual-e5-large-instruct")
S9_UNITS = ("message", "exchange", HYBRID)
UNIT_LABELS = {"message": "message only", "exchange": "exchange only", HYBRID: "message keyword + exchange embedding"}
DEPLOYED_UNIT = HYBRID  # the live store: exchange embeddings plus keyword legs (spec §12 item 2)
METRICS = ("recall@5", "recall@10", "mrr@10", "recall@1", "ndcg@10")  # the first three are the spec's; the last two the paper row's
PRIMARY = "recall@10"
SYSTEM = "rrf"
UNIT_ORDER = (HYBRID, "exchange", "message")
MODEL_ORDER = ("BAAI/bge-m3", "intfloat/multilingual-e5-large-instruct", "Qwen/Qwen3-Embedding-0.6B")
CONFIDENCE = 0.95
SEED = 20261219
RESAMPLES = 10_000
NOT_A_RESULT = "NOT A RESULT: synthetic smoke dataset, wiring check only; says nothing about retrieval quality"
JSON_NAME, MD_NAME = "retrieval_selection.json", "retrieval_selection.md"
WINNER_RULE = (
    "Primary metric recall@10 of the fused (rrf) system. Leader = highest mean (ties: higher MRR@10, then the order "
    "below). A cell is tied with the leader when the 95% paired bootstrap interval of (leader - cell) on recall@10 "
    "includes 0. Among the leader and the cells tied with it, the winner is the first by unit (message keyword + "
    "exchange embedding, exchange, message), then model (bge-m3, multilingual-e5-large-instruct, "
    "Qwen3-Embedding-0.6B). The winner's model becomes OwnerConfig.embed_model. recall@5, recall@1 and nDCG@10 are "
    "reported with the same paired intervals and decide nothing."
)


class InputError(ValueError):
    """A malformed corpus or items line; names the line number only, never its content."""


@dataclass(frozen=True)
class BenchInputs:
    records: list[Record]
    items: list[Item]
    item_ids: list[str]
    manifest_sha256: str | None  # None only for the smoke dataset
    smoke: bool


# --- inputs ----------------------------------------------------------------------------------------------------

def _jsonl(path: Path, what: str):
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as e:
        raise InputError(f"{what}: cannot be read ({type(e).__name__})") from None
    for no, raw in enumerate(lines, start=1):
        if raw.strip():
            try:
                yield no, json.loads(raw)
            except ValueError:
                raise InputError(f"{what} line {no}: not JSON") from None


def load_corpus(path: Path) -> list[Record]:
    out, seen = [], set()
    for no, r in _jsonl(path, "corpus"):
        try:
            rec = Record(str(r["id"]), str(r["thread"]), str(r["author"]), str(r["text"]), int(r["order"]), r.get("ts"))
        except (KeyError, TypeError, ValueError):
            raise InputError(f"corpus line {no}: need id, thread, author, text, order") from None
        if rec.id in seen:
            raise InputError(f"corpus line {no}: duplicate id")
        seen.add(rec.id)
        out.append(rec)
    return out


def frozen_items(manifest: dict, frozen, items_path: Path | None) -> tuple[list[str], list[Item]]:
    """(item ids, items). From `--items` when given, else the manifest's items that carry a query."""
    ids: list[str] = []
    items: list[Item] = []
    if items_path is not None:
        for no, r in _jsonl(items_path, "items"):
            rel = r.get("relevant") if isinstance(r, dict) else None
            if not (isinstance(r, dict) and isinstance(r.get("item_id"), str) and isinstance(r.get("query"), str)
                    and isinstance(rel, list) and rel and all(isinstance(x, str) for x in rel)):
                raise InputError(f"items line {no}: need item_id, query and relevant (non-empty list of ids)")
            if not all(frozen.contains(x) for x in rel):
                raise FreezeError(f"items line {no}: names a Record that is not a test item of the frozen manifest")
            ids.append(r["item_id"])
            items.append(Item(r["query"], frozenset(rel)))
    else:
        for n, it in enumerate(manifest["items"]):
            if isinstance(it, dict) and isinstance(it.get("query"), str) and it.get("record_ids"):
                ids.append(str(it.get("item_id", f"manifest:{n}")))
                items.append(Item(it["query"], frozenset(it["record_ids"])))
    if not items:
        raise FreezeError("no retrieval items: the manifest has no items with a query and no --items file was given")
    if len(set(ids)) != len(ids):
        raise InputError("duplicate item_id")
    return ids, items


def frozen_inputs(manifest_path, expected_sha256, corpus_path, items_path=None) -> BenchInputs:
    v = load_verified(manifest_path, expected_sha256)
    ids, items = frozen_items(v.manifest, v.frozen, Path(items_path) if items_path else None)
    records = load_corpus(Path(corpus_path))
    known = {r.id for r in records}
    if any(not it.relevant <= known for it in items):
        raise InputError("an item's relevant Record is missing from the corpus")
    return BenchInputs(records, items, ids, v.sha256, smoke=False)


def smoke_inputs(*, messages_per_chat: int = 30, seed: int = 0) -> BenchInputs:
    import tempfile

    from ..synthetic import generate

    with tempfile.TemporaryDirectory() as tmp:
        records, items = smoke_dataset(generate(Path(tmp), seed=seed, messages_per_chat=messages_per_chat))
    return BenchInputs(records, items, [f"smoke:{n}" for n in range(len(items))], None, smoke=True)


# --- statistics ------------------------------------------------------------------------------------------------

def resample_indices(n_items: int, *, seed: int, resamples: int):
    """`resamples` x `n_items` item indices drawn with replacement, one fixed draw shared by every cell (pairing)."""
    import numpy as np

    if n_items < 1 or resamples < 1:
        raise ValueError("need at least one item and one resample")
    return np.random.Generator(np.random.PCG64(seed)).integers(0, n_items, size=(resamples, n_items))


def percentile_interval(values, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """Two-sided percentile interval: the floor((1-c)/2 * R)-th and ceil((1+c)/2 * R)-th smallest of R values."""
    import math

    import numpy as np

    v = np.sort(np.asarray(values, dtype=float))
    r = len(v)
    lo = v[max(0, math.floor((1 - confidence) / 2 * r))]
    hi = v[min(r - 1, math.ceil((1 + confidence) / 2 * r) - 1)]
    return float(lo), float(hi)


def paired_stats(per_cell: dict[str, dict[str, list[float]]], *, seed: int = SEED, resamples: int = RESAMPLES,
                 confidence: float = CONFIDENCE) -> tuple[dict, list[dict]]:
    """per_cell: {cell: {metric: [score per item]}} (same items, same order, in every cell).
    Returns ({cell: {metric: {"mean", "ci"}}}, [{"a", "b", "metric", "mean_diff", "ci"} for every pair a < b])."""
    import numpy as np

    cells = list(per_cell)
    n = {len(v) for c in cells for v in per_cell[c].values()}
    if len(n) != 1:
        raise ValueError("every cell must score the same items")
    idx = resample_indices(n.pop(), seed=seed, resamples=resamples)
    boot = {c: {m: np.asarray(per_cell[c][m], dtype=float)[idx].mean(axis=1) for m in per_cell[c]} for c in cells}
    summary = {c: {m: {"mean": round(float(np.mean(per_cell[c][m])), 6),
                       "ci": [round(x, 6) for x in percentile_interval(boot[c][m], confidence)]} for m in per_cell[c]} for c in cells}
    pairs = []
    for i, a in enumerate(cells):
        for b in cells[i + 1:]:
            for m in per_cell[a]:
                diff = float(np.mean(per_cell[a][m]) - np.mean(per_cell[b][m]))
                pairs.append({"a": a, "b": b, "metric": m, "mean_diff": round(diff, 6),
                              "ci": [round(x, 6) for x in percentile_interval(boot[a][m] - boot[b][m], confidence)]})
    return summary, pairs


def cell_key(model: str, unit: str) -> str:
    return f"{model}|{unit}"


def _split(key: str) -> tuple[str, str]:
    model, unit = key.rsplit("|", 1)
    return model, unit


def _rank(order: Sequence[str], value: str) -> int:
    return order.index(value) if value in order else len(order)


def choose_winner(summary: dict, pairs: list[dict], *, primary: str = PRIMARY) -> dict:
    """`WINNER_RULE` applied to `paired_stats`' output."""
    cells = list(summary)

    def pref(c: str) -> tuple[int, int, str]:
        model, unit = _split(c)
        return _rank(UNIT_ORDER, unit), _rank(MODEL_ORDER, model), c

    leader = min(cells, key=lambda c: (-summary[c][primary]["mean"], -summary[c]["mrr@10"]["mean"], pref(c)))
    diff_ci: dict[str, tuple[float, float]] = {leader: (0.0, 0.0)}
    for p in pairs:
        if p["metric"] != primary:
            continue
        if p["a"] == leader:
            diff_ci[p["b"]] = tuple(p["ci"])
        elif p["b"] == leader:
            diff_ci[p["a"]] = (-p["ci"][1], -p["ci"][0])  # leader - a = -(a - leader)
    tied = sorted((c for c in cells if diff_ci[c][0] <= 0), key=pref)
    winner = tied[0]
    model, unit = _split(winner)
    return {"leader": leader, "tied_with_leader": tied, "winner": {"model": model, "unit": unit},
            "embed_model": model, "unit_change_needed": unit != DEPLOYED_UNIT,
            "leader_minus_cell_ci": {c: [round(x, 6) for x in diff_ci[c]] for c in cells}, "primary": primary}


# --- the run ---------------------------------------------------------------------------------------------------

def resolve_revision(name: str) -> str:
    """The Hub commit sha a model id points at now (needs `huggingface_hub`, which the `bench` extra brings)."""
    from huggingface_hub import HfApi

    return HfApi().model_info(name).sha


def real_factory(*, threads: int | None, revisions: dict[str, str]) -> Callable:
    from .retrieval_bench import SentenceTransformerEmbedder

    def build(name: str):
        rev = revisions.get(name) or resolve_revision(name)
        revisions[name] = rev
        return SentenceTransformerEmbedder(name, threads=threads, revision=rev)

    return build


def select(inputs: BenchInputs, *, embedder_factory: Callable, models: Sequence[str] = S9_MODELS, units: Sequence[str] = S9_UNITS,
           revisions: dict[str, str] | None = None, seed: int = SEED, resamples: int = RESAMPLES, code_version: str | None = None,
           created_at: datetime | None = None) -> dict:
    """Run every cell and return the report (a dict; `write_report` writes it)."""
    if inputs.smoke == bool(inputs.manifest_sha256):
        raise FreezeError("a result needs a verified frozen manifest; only the smoke dataset runs without one")
    revisions = dict(revisions or {})
    built: dict[str, str] = {}

    def factory(name: str):
        e = embedder_factory(name)
        built[name] = str(getattr(e, "revision", None) or revisions.get(name) or "unpinned")
        return e

    rows = run(inputs.records, inputs.items, list(models), list(units), embedder_factory=factory, per_item=True)
    per_cell = {cell_key(r["model"], r["unit"]): {m: [s[m] for s in r["per_item"][SYSTEM]] for m in METRICS} for r in rows}
    summary, pairs = paired_stats(per_cell, seed=seed, resamples=resamples)
    decision = choose_winner(summary, pairs)
    cells = [{"model": r["model"], "unit": r["unit"], "unit_label": UNIT_LABELS.get(r["unit"], r["unit"]),
              "units_built": r["_meta"]["units"], "means": {m: summary[cell_key(r["model"], r["unit"])][m]["mean"] for m in METRICS},
              "ci": {m: summary[cell_key(r["model"], r["unit"])][m]["ci"] for m in METRICS},
              "systems": {s: r[s] for s in ("dense", "bm25", "rrf")}} for r in rows]
    return {
        "status": NOT_A_RESULT if inputs.smoke else "result",
        "dataset": "smoke" if inputs.smoke else "frozen",
        "manifest_sha256": inputs.manifest_sha256,
        "items": len(inputs.items),
        "records": len(inputs.records),
        "created_at": (created_at or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "code_version": code_version or code_version_now(),
        "seed": seed,
        "resamples": resamples,
        "confidence": CONFIDENCE,
        "interval": "paired percentile bootstrap over items (one shared resample of item indices for every cell)",
        "system": SYSTEM,
        "metrics": list(METRICS),
        "models": [{"name": m, "revision": built.get(m, "unpinned")} for m in models],
        "units": list(units),
        "self_hosted_only": True,
        "rule": WINNER_RULE,
        "cells": cells,
        "paired": pairs,
        "decision": decision,
    }


def _fmt(mean: float, ci: Sequence[float]) -> str:
    return f"{mean:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def markdown(report: dict) -> str:
    d = report["decision"]
    lines = [f"# S9 retrieval selection: {report['status']}", "",
             f"Dataset: {report['dataset']}; manifest sha256: {report['manifest_sha256'] or 'none'}; items: {report['items']}; "
             f"Records: {report['records']}; code: {report['code_version']}; seed {report['seed']}, {report['resamples']} resamples, "
             f"{int(report['confidence'] * 100)}% {report['interval']}. System: {report['system']}.", "",
             "Models: " + ", ".join(f"{m['name']} @ {m['revision']}" for m in report["models"]), "",
             "| Model | Unit | " + " | ".join(METRICS) + " | leader - cell, recall@10 |", "|---|---|" + "---|" * (len(METRICS) + 1)]
    for c in report["cells"]:
        key = cell_key(c["model"], c["unit"])
        lo, hi = d["leader_minus_cell_ci"][key]
        cols = " | ".join(_fmt(c["means"][m], c["ci"][m]) for m in METRICS)
        lines.append(f"| {c['model']} | {c['unit_label']} | {cols} | [{lo:.3f}, {hi:.3f}]{' tied' if key in d['tied_with_leader'] else ''} |")
    w = d["winner"]
    lines += ["", f"Rule: {report['rule']}", "",
              f"Leader: {d['leader']}. Tied with the leader: {', '.join(d['tied_with_leader'])}.",
              f"Winner: {w['model']} with {UNIT_LABELS.get(w['unit'], w['unit'])}. Set `[embedding] model = \"{d['embed_model']}\"`"
              + (" and change the store: the winning unit is not the deployed one." if d["unit_change_needed"] else ".")]
    return "\n".join(lines) + "\n"


def write_report(report: dict, out_dir: Path) -> tuple[Path, Path]:
    """Write both files to `out_dir` (outside the public repo; never overwrites an earlier report)."""
    refuse_public_repo(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = out_dir / JSON_NAME, out_dir / MD_NAME
    if any(p.exists() for p in paths):
        raise FileExistsError(f"{out_dir} already holds a selection report; use a new --out directory")
    with paths[0].open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    with paths[1].open("x", encoding="utf-8") as f:
        f.write(markdown(report))
    return paths


def main(argv: Sequence[str] | None = None, *, embedder_factory: Callable | None = None) -> int:
    ap = argparse.ArgumentParser(prog="splinter.eval.retrieval_select", description="S9: 3 models x 3 units, paired CIs, winner by rule")
    ap.add_argument("--manifest", type=Path, help="the frozen test-set manifest (private)")
    ap.add_argument("--expect-sha256", help="the manifest sha256 published in the freeze addendum")
    ap.add_argument("--corpus", type=Path, help="JSON Lines of Records: id, thread, author, text, order, ts")
    ap.add_argument("--items", type=Path, help="JSON Lines {item_id, query, relevant}; default: the manifest's items with a query")
    ap.add_argument("--smoke-not-a-result", action="store_true", help="synthetic smoke dataset; the report is stamped NOT A RESULT")
    ap.add_argument("--out", type=Path, required=True, help="private output directory (refused inside the public repo)")
    ap.add_argument("--models", nargs="+", default=list(S9_MODELS))
    ap.add_argument("--revision", action="append", default=[], metavar="MODEL=SHA", help="pin a model's Hub revision (default: resolve now)")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    args = ap.parse_args(argv)
    revisions = dict(r.split("=", 1) for r in args.revision if "=" in r)
    try:
        refuse_public_repo(args.out)  # before any model is loaded
        if args.smoke_not_a_result:
            if args.manifest or args.corpus or args.items:
                ap.error("--smoke-not-a-result takes no manifest, corpus or items")
            inputs = smoke_inputs()
        else:
            if args.corpus is None:
                ap.error("--corpus is required with a frozen manifest")
            inputs = frozen_inputs(args.manifest, args.expect_sha256, args.corpus, args.items)
        factory = embedder_factory or real_factory(threads=args.threads, revisions=revisions)
        report = select(inputs, embedder_factory=factory, models=args.models, revisions=revisions, seed=args.seed,
                        resamples=args.resamples)
        paths = write_report(report, args.out)
    except (FreezeError, InputError, PublicRepoError, FileExistsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    d = report["decision"]
    print(json.dumps({"status": report["status"], "winner": d["winner"], "tied_with_leader": d["tied_with_leader"],
                      "json": str(paths[0]), "markdown": str(paths[1])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
