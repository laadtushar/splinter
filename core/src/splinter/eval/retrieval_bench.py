"""Retrieval comparison harness: model x unit, dense + lexical + RRF fusion.

Takes a corpus of Records, a set of (query, relevant record ids) items, an embedding model
and a unit (message / exchange / ~256-token window), builds a dense index and a BM25 index
over the units, fuses the two rankings with reciprocal rank fusion (k=60) and reports
Recall@k, MRR@10 and nDCG@10. The decided design stores one Record per message and returns
an exchange of about 256 tokens; this harness measures what each unit choice costs or buys.

Scoring is against Records, whatever the unit: a unit counts as relevant when it contains a
relevant Record. Recall@k is the share of relevant Records covered by the Records of the top-k
units, so a longer unit can cover more Records per slot; that is the trade being measured.
MRR@10 and nDCG@10 are over units (binary gain; the ideal ranking puts every relevant unit first).

Real items arrive later as a frozen set manifest (`load_manifest`); the smoke dataset
(`smoke_dataset`) is built from the synthetic corpus only and says nothing about quality.

Heavy dependencies (sentence-transformers) are the optional `bench` extra and are imported
only by `SentenceTransformerEmbedder`; everything else runs on the standard library and numpy.
Run: python -m splinter.eval.retrieval_bench --smoke --models Qwen/Qwen3-Embedding-0.6B
"""

from __future__ import annotations

import argparse
import json
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

UNITS = ("message", "exchange", "window")
HYBRID = "msgkw+exemb"  # message keyword (BM25 over messages) + exchange embedding; an evaluation unit, not a build unit
EVAL_UNITS = UNITS + (HYBRID,)
SYSTEMS = ("dense", "bm25", "rrf")
RRF_K = 60
KS = (1, 5, 10)
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class Record:
    """One message. `order` is its position in the thread; `ts` (epoch seconds) is optional."""

    id: str
    thread: str
    author: str
    text: str
    order: int
    ts: float | None = None


@dataclass(frozen=True)
class Item:
    query: str
    relevant: frozenset[str]  # Record ids


@dataclass(frozen=True)
class Unit:
    id: str
    record_ids: tuple[str, ...]
    text: str


def approx_tokens(text: str) -> int:
    """Cheap token estimate (no tokenizer download): ~1.3 tokens per word, at least 1."""
    return max(1, math.ceil(len(text.split()) * 1.3))


def build_units(
    records: Sequence[Record],
    unit: str,
    *,
    target_tokens: int = 256,
    count_tokens: Callable[[str], int] = approx_tokens,
    gap_seconds: float = 6 * 3600,
) -> list[Unit]:
    """Cut records (any order; grouped by thread, sorted by `order`) into retrieval units.

    message:  one unit per Record.
    exchange: consecutive Records of a thread, closed when adding the next would pass
              `target_tokens`, or when `gap_seconds` passes between timestamped Records.
              No overlap: every Record is in exactly one exchange.
    window:   fixed ~`target_tokens` windows over a thread, ignoring gaps, stride half a window
              (50% overlap), so a Record is in one or two windows.
    """
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")
    threads: dict[str, list[Record]] = {}
    for r in records:
        threads.setdefault(r.thread, []).append(r)
    units: list[Unit] = []
    for thread in sorted(threads):
        rs = sorted(threads[thread], key=lambda r: r.order)
        if unit == "message":
            units += [Unit(r.id, (r.id,), r.text) for r in rs]
            continue
        sizes = [count_tokens(r.text) for r in rs]
        spans = _exchange_spans(rs, sizes, target_tokens, gap_seconds) if unit == "exchange" else _window_spans(sizes, target_tokens)
        for a, b in spans:
            chunk = rs[a:b]
            units.append(Unit(f"{thread}:{unit}:{a}-{b}", tuple(r.id for r in chunk), "\n".join(r.text for r in chunk)))
    return units


def _exchange_spans(rs: list[Record], sizes: list[int], target: int, gap: float) -> list[tuple[int, int]]:
    spans, start, total = [], 0, 0
    for i, size in enumerate(sizes):
        gapped = i > start and rs[i].ts is not None and rs[i - 1].ts is not None and rs[i].ts - rs[i - 1].ts > gap
        if i > start and (total + size > target or gapped):
            spans.append((start, i))
            start, total = i, 0
        total += size
    if start < len(sizes):
        spans.append((start, len(sizes)))
    return spans


def _window_spans(sizes: list[int], target: int) -> list[tuple[int, int]]:
    spans, start, n = [], 0, len(sizes)
    while start < n:
        end, total = start, 0
        while end < n and (end == start or total + sizes[end] <= target):
            total += sizes[end]
            end += 1
        spans.append((start, end))
        if end >= n:
            break
        # advance by about half a window, always by at least one Record
        half, advanced = target // 2, 0
        nxt = start
        while nxt < end and advanced < half:
            advanced += sizes[nxt]
            nxt += 1
        start = max(nxt, start + 1)
    return spans


# ---- lexical ---------------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) over pre-tokenised documents, standard library only."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(docs)) if docs else 0.0
        df: Counter[str] = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for c, ln in zip(self.tf, self.len):
            norm = self.k1 * (1 - self.b + self.b * ln / self.avg) if self.avg else self.k1
            out.append(sum(self.idf[t] * c[t] * (self.k1 + 1) / (c[t] + norm) for t in terms if t in c))
        return out


# ---- dense -----------------------------------------------------------------------------------


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str], *, query: bool) -> "np.ndarray":  # noqa: F821
        """L2-normalised float32 matrix, one row per text."""


# Query/passage prefixes per model family, from each model card.
_E5_INSTRUCT = "Instruct: Given a question, retrieve chat messages that answer it\nQuery: "
_QWEN_INSTRUCT = "Instruct: Given a question, retrieve chat messages that answer it\nQuery:"
MODEL_PREFIXES: dict[str, tuple[str, str]] = {  # name -> (query prefix, passage prefix)
    "Qwen/Qwen3-Embedding-0.6B": (_QWEN_INSTRUCT, ""),
    "BAAI/bge-m3": ("", ""),
    "intfloat/multilingual-e5-large-instruct": (_E5_INSTRUCT, ""),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
}


class SentenceTransformerEmbedder:
    """Needs the `bench` extra. `threads` pins torch's CPU threads (2 mimics 2 vCPU).

    `embed` runs one call at a time: replay workers (`replay --workers N`) and the served app's thread pool share one
    instance, and a Hugging Face fast tokenizer raises "Already borrowed" when two threads use it at once
    (huggingface/tokenizers#537). The lock serialises only the embedding step of each turn."""

    def __init__(self, name: str, *, threads: int | None = None, backend: str = "torch", max_seq_length: int = 512, batch_size: int = 16,
                 revision: str | None = None):
        import torch  # bench extra
        from sentence_transformers import SentenceTransformer

        if threads:
            torch.set_num_threads(threads)
        self.name, self.batch_size, self.revision = name, batch_size, revision
        self.model = SentenceTransformer(name, backend=backend, device="cpu", revision=revision)
        self.model.max_seq_length = max_seq_length
        self.qp, self.pp = MODEL_PREFIXES.get(name, ("", ""))
        self._lock = threading.Lock()

    def embed(self, texts, *, query):
        prefix = self.qp if query else self.pp
        with self._lock:
            return self.model.encode([prefix + t for t in texts], batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True)


def rank_desc(scores: Sequence[float], depth: int) -> list[int]:
    """Indices of the top `depth` scores, best first; ties broken by index so runs repeat."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:depth]


def rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K, depth: int = 100) -> list[int]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank), rank from 1."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking[:depth], start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=lambda d: (-fused[d], d))


# ---- metrics ---------------------------------------------------------------------------------


def score_ranking(ranked_units: Sequence[Unit], relevant: frozenset[str], all_units: Sequence[Unit]) -> dict[str, float]:
    hit = [bool(relevant.intersection(u.record_ids)) for u in ranked_units]
    out: dict[str, float] = {}
    for k in KS:
        covered = set().union(*(u.record_ids for u in ranked_units[:k])) if ranked_units[:k] else set()
        out[f"recall@{k}"] = len(covered & relevant) / len(relevant)
    out["mrr@10"] = next((1 / (i + 1) for i, h in enumerate(hit[:10]) if h), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, h in enumerate(hit[:10]) if h)
    n_rel_units = sum(1 for u in all_units if relevant.intersection(u.record_ids))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(n_rel_units, 10)))
    out["ndcg@10"] = dcg / ideal if ideal else 0.0
    return out


def item_scores(
    records: Sequence[Record],
    items: Sequence[Item],
    embedder: Embedder,
    unit: str,
    *,
    target_tokens: int = 256,
    count_tokens: Callable[[str], int] = approx_tokens,
    depth: int = 100,
) -> tuple[dict[str, list[dict[str, float]]], int]:
    """Per-item metrics for one model x unit: ({system: [metrics of item 0, item 1, ...]}, number of units).

    `unit` is one of `EVAL_UNITS`. For `HYBRID` ("message keyword + exchange embedding", spec S9 and §12
    item 2: embed exchange units only, keep keyword search on messages) BM25 ranks message units and the
    embedder ranks exchange units; the message ranking is lifted to the exchange that holds each message
    (an exchange takes the rank of its best message) and fused with the dense ranking by `rrf`. Every
    system of a hybrid cell is scored over exchange units, so its recall@k counts k exchanges."""
    if unit not in EVAL_UNITS:
        raise ValueError(f"unit must be one of {EVAL_UNITS}, got {unit!r}")
    if not items:
        raise ValueError("no items to evaluate")
    known = {r.id for r in records}
    for it in items:
        if not it.relevant or not it.relevant <= known:
            raise ValueError(f"item {it.query!r} has no relevant ids, or ids outside the corpus")
    dense_unit = "exchange" if unit == HYBRID else unit
    units = build_units(records, dense_unit, target_tokens=target_tokens, count_tokens=count_tokens)
    doc_vecs = embedder.embed([u.text for u in units], query=False)
    q_vecs = embedder.embed([it.query for it in items], query=True)
    if unit == HYBRID:
        messages = build_units(records, "message", target_tokens=target_tokens, count_tokens=count_tokens)
        bm25 = BM25([m.text for m in messages])
        holder = {rid: n for n, u in enumerate(units) for rid in u.record_ids}
    else:
        bm25 = BM25([u.text for u in units])
    out: dict[str, list[dict[str, float]]] = {s: [] for s in SYSTEMS}
    for it, qv in zip(items, q_vecs):
        dense = rank_desc((doc_vecs @ qv).tolist(), depth)
        if unit == HYBRID:
            lexical = list(dict.fromkeys(holder[messages[i].record_ids[0]] for i in rank_desc(bm25.scores(it.query), len(messages))))[:depth]
        else:
            lexical = rank_desc(bm25.scores(it.query), depth)
        for system, ranking in (("dense", dense), ("bm25", lexical), ("rrf", rrf([dense, lexical], depth=depth))):
            out[system].append(score_ranking([units[i] for i in ranking], it.relevant, units))
    return out, len(units)


def evaluate(
    records: Sequence[Record],
    items: Sequence[Item],
    embedder: Embedder,
    unit: str,
    *,
    target_tokens: int = 256,
    count_tokens: Callable[[str], int] = approx_tokens,
    depth: int = 100,
) -> dict[str, dict[str, float]]:
    """Mean metrics for one model x unit, for the systems dense, bm25 and rrf (dense + bm25)."""
    per_item, n_units = item_scores(records, items, embedder, unit, target_tokens=target_tokens, count_tokens=count_tokens, depth=depth)
    means = {s: {m: round(sum(row[m] for row in rows) / len(rows), 4) for m in rows[0]} for s, rows in per_item.items()}
    return means | {"_meta": {"units": n_units, "items": len(items)}}


# ---- inputs ----------------------------------------------------------------------------------


def load_manifest(path: Path) -> tuple[list[Record], list[Item]]:
    """Read a frozen set manifest: {"records": [{id, thread, author, text, order, ts?}],
    "items": [{"query": str, "relevant": [record id, ...]}]}. Extra keys are ignored.
    Hash-checking and provenance fields belong to whoever freezes the set."""
    data = json.loads(path.read_text(encoding="utf-8"))
    records = [Record(r["id"], r["thread"], r["author"], r["text"], int(r["order"]), r.get("ts")) for r in data["records"]]
    items = [Item(i["query"], frozenset(i["relevant"])) for i in data["items"]]
    return records, items


# Paraphrase templates for the synthetic generator's lines (splinter.synthetic). {name}, {stranger},
# {phone}, {email} come from each message's labelled spans. Hand-written Hinglish/English; synthetic only.
_PARAPHRASES: list[tuple[str, list[str]]] = [
    ("bhi aa raha hai", ["{name} ke aane ke baare mein kya bola tha?", "who did the owner say is coming along?"]),
    ("aaj nahi ho payega", ["kisne bola ki aaj mil nahi sakte?", "who cancelled plans for today?"]),
    ("call me on", ["which number should I call back on?", "kal call karne ke liye number kya tha?"]),
    ("send the deck to", ["deck kis email par bhejna hai?", "which address gets the deck?"]),
    ("met {stranger} at the gym", ["gym mein {stranger} se kaun mila?", "who ran into {stranger} at the gym?"]),
    ("tired of this job", ["job chhodne ka mann kisne banaya?", "who is thinking about quitting work?"]),
    ("BP is high", ["blood pressure ke baare mein kya likha tha?", "who has a health scare they are hiding?"]),
    ("haven't told my parents about the loan", ["loan ke baare mein ghar walon ko kya nahi bataya?", "what is being kept from parents?"]),
    ("too many drinks", ["raat ko zyada peene ki baat kisne ki?", "who admitted drinking too much?"]),
    ("ko bhi bol dena", ["{name} ko kya batana tha?", "who should be told as well?"]),
    ("my number changed", ["naya phone number kya hai?", "who got a new phone number?"]),
    ("se baat hui? wo bhi aayega", ["{stranger} aayega ya nahi?", "is {stranger} joining?"]),
    ("antidepressants", ["dawai ke baare mein kisne bataya?", "who mentioned taking medication since March?"]),
    ("therapist thinks it's anxiety", ["therapist ne kya kaha?", "what did the therapist suggest?"]),
]


def smoke_dataset(manifest: dict, *, per_template: int = 2) -> tuple[list[Record], list[Item]]:
    """Records and paraphrase queries from `splinter.synthetic.generate`'s manifest (its dict).

    One Record per synthetic message. For each message template, up to `per_template` distinct
    messages (different slot values) get one paraphrase each; every Record with identical text is
    relevant. Smoke test only: the templates repeat, so scores here prove wiring, not quality."""
    records = [Record(f"{m['chat']}#{m['index']}", m["chat"], m["author"], m["text"], m["index"]) for m in manifest["messages"]]
    by_text: dict[str, list[str]] = {}
    for r in records:
        by_text.setdefault(r.text, []).append(r.id)
    spans_of = {f"{m['chat']}#{m['index']}": {s["kind"]: s["value"] for s in m["spans"]} for m in manifest["messages"]}
    seen_per_template: Counter[str] = Counter()
    items: list[Item] = []
    for text in sorted(by_text):
        first = by_text[text][0]
        for key, paraphrases in _PARAPHRASES:
            if key.format(stranger=spans_of[first].get("stranger", "")) in text:
                if seen_per_template[key] >= per_template:
                    break
                seen_per_template[key] += 1
                values = {"name": spans_of[first].get("name", "someone"), "stranger": spans_of[first].get("stranger", "someone")}
                for p in paraphrases:
                    items.append(Item(p.format(**values), frozenset(by_text[text])))
                break
    return records, items


def run(records, items, model_names, units, *, threads=None, backend="torch", target_tokens=256, embedder_factory=None,
        per_item=False) -> list[dict]:
    """One row per model x unit. `embedder_factory(name)` builds the embedder (default: the real
    `SentenceTransformerEmbedder`, which needs the `bench` extra; tests pass a fake). Each model is built once
    and its passage embeddings are reused across units that embed the same texts (exchange and the hybrid).
    With `per_item`, each row also carries `per_item`: {system: [metrics per item, in item order]}."""
    rows = []
    for name in model_names:
        embedder = (embedder_factory or (lambda n: SentenceTransformerEmbedder(n, threads=threads, backend=backend)))(name)
        cached = _CachedEmbedder(embedder)
        for unit in units:
            scores, n_units = item_scores(records, items, cached, unit, target_tokens=target_tokens)
            means = {s: {m: round(sum(r[m] for r in rs) / len(rs), 4) for m in rs[0]} for s, rs in scores.items()}
            row = {"model": name, "unit": unit, "backend": backend, "threads": threads, **means, "_meta": {"units": n_units, "items": len(items)}}
            if per_item:
                row["per_item"] = scores
            rows.append(row)
    return rows


class _CachedEmbedder:
    """Remembers the last matrix per (query flag, texts), so a second unit over the same texts is not embedded twice."""

    def __init__(self, inner):
        self.inner, self.name, self._memo = inner, inner.name, {}

    def embed(self, texts, *, query):
        import hashlib

        key = (query, hashlib.sha256("\x1f".join(texts).encode("utf-8")).hexdigest())
        if key not in self._memo:
            self._memo = {k: v for k, v in self._memo.items() if k[0] != query}  # one matrix per flag: bounded memory
            self._memo[key] = self.inner.embed(texts, query=query)
        return self._memo[key]


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="frozen set manifest (JSON)")
    src.add_argument("--smoke", action="store_true", help="synthetic smoke dataset (wiring check only)")
    ap.add_argument("--models", nargs="+", default=list(MODEL_PREFIXES)[:3])
    ap.add_argument("--units", nargs="+", default=list(UNITS), choices=EVAL_UNITS)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--backend", default="torch", choices=["torch", "onnx"])
    ap.add_argument("--smoke-messages", type=int, default=60, help="messages per synthetic chat for --smoke")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.smoke:
        import tempfile

        from splinter.synthetic import generate

        with tempfile.TemporaryDirectory() as tmp:
            records, items = smoke_dataset(generate(Path(tmp), seed=0, messages_per_chat=args.smoke_messages))
    else:
        records, items = load_manifest(args.manifest)
    rows = run(records, items, args.models, args.units, threads=args.threads, backend=args.backend)
    text = json.dumps(rows, indent=1)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
