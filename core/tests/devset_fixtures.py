"""A synthetic world for the pre-T dev set and the S9 selection: invented Records on both sides of T, a frozen
manifest that blocks some of them, and fake embedders that each understand one side's vocabulary only.

No real data: every text is made of placeholder words (`devd7`, `frzq3`); no model is downloaded."""

from __future__ import annotations

import hashlib
import json
import zlib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from splinter.eval import devset
from splinter.eval.frozen import load_verified
from splinter.eval.retrieval_bench import tokenize
from splinter.eval.testset import Candidate, canonical_bytes, exchange_context, manifest_hash, manifest_item, memory_qa_item

T = "2026-07"
T_START = datetime(2026, 7, 1)


def rid(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _cand(name, when, thread, order, text, rel="friend", quotable=True, vault=()):
    return Candidate(rid(name), when, "whatsapp", rel, "own", quotable, tuple(vault), text, thread, order)


def candidates() -> list[Candidate]:
    """Pre-T threads p0..p9 (Jan to Jun 2026), post-T threads f0..f9 (Jul to Nov), and edge threads:
    x: an exchange spanning T whose post-T reply is a test item (its pre-T messages are its context_ids);
    y: an exchange spanning T with no test item (its pre-T messages touch post-T Records);
    z: pre-T, one message named by a frozen style item without context_ids (its exchange mates are clear in the
       manifest but must still stay out); plus a message at T's first instant and an ineligible (Vault) message."""
    out: list[Candidate] = []
    n = 0
    for side, threads, first in (("dev", "p", datetime(2026, 1, 3)), ("frz", "f", datetime(2026, 7, 3))):
        for t in range(10):
            for k in range(12):
                rel = "friend" if t % 2 == 0 else "family"
                when = first + timedelta(days=t * 15 + k, hours=10 * (k % 2))  # a day apart: one message per exchange
                out.append(_cand(f"{side}{n}", when, f"{threads}{t}", k, f"filler words in {threads}{t} about {side}d{n} and more filler", rel))
                n += 1
    for k, when in enumerate([T_START - timedelta(hours=3), T_START - timedelta(hours=2), T_START + timedelta(hours=1)]):
        out.append(_cand(f"x{k}", when, "x", k, f"edge words spanning x{k} message here"))
    for k, when in enumerate([T_START - timedelta(hours=4), T_START + timedelta(hours=2)]):
        out.append(_cand(f"y{k}", when, "y", k, f"edge words spanning y{k} message here"))
    for k in range(3):
        out.append(_cand(f"z{k}", datetime(2026, 3, 10, 12) + timedelta(minutes=k), "z", k, f"zone words zz{k} message here"))
    out.append(_cand("at_t", T_START, "solo1", 0, "a message at the very first instant of T"))
    out.append(_cand("vault", datetime(2026, 2, 1), "solo2", 0, "a vault message with enough words", vault=("health",)))
    return out


def frozen_manifest(cands: list[Candidate], *, every: int = 3) -> dict:
    """Memory-QA test items on every `every`-th post-T Record (query `what about frzqN in fK`), the spanning reply x2, and a
    style item on the pre-T z0 with no context_ids."""
    ctx = exchange_context(cands)
    by = {c.content_hash: c for c in cands}
    items = []
    for c in cands:
        if c.thread.startswith("f") and int(c.text.split("frzd")[1].split()[0]) % every == every - 1:
            num = c.text.split("frzd")[1].split()[0]
            items.append(memory_qa_item(("friend", "whatsapp", "own"), c.content_hash, ctx.get(c.content_hash, []),
                                        item_id=f"q{num}", query=f"what about frzq{num} in {c.thread}", as_of=c.event_date.isoformat()))
    x2 = rid("x2")
    items.append(manifest_item("style_pairwise", ("friend", "whatsapp", "own"), [x2], ctx.get(x2, []), arm_seed=1))
    items.append(manifest_item("style_pairwise", ("friend", "whatsapp", "own"), [rid("z0")], [], arm_seed=1))
    assert by[x2].event_date >= T_START
    return {"version": 2, "t": T, "seed": 1, "floor": 5, "min_tokens": 3, "items": items}


def write_frozen(tmp: Path, manifest: dict) -> tuple[Path, str]:
    p = tmp / "frozen.json"
    p.write_bytes(canonical_bytes(manifest))
    return p, manifest_hash(manifest)


def dev_queries(cands: list[Candidate]) -> dict[str, str]:
    """One question per pre-T Record: `which note in pK mentions devqN` for the Record holding `devdN` in thread pK. The
    thread word gives BM25 the thread (12 Records, tied), so only a model that links devqN to devdN finds the Record."""
    out = {}
    for c in cands:
        if "devd" in c.text:
            out[c.content_hash] = f"which note in {c.thread} mentions devq{c.text.split('devd')[1].split()[0]}"
        else:
            out[c.content_hash] = f"what did the {c.thread} thread say"
    return out


def write_records(tmp: Path, cands: list[Candidate]) -> Path:
    p = tmp / "records.jsonl"
    p.write_text("".join(json.dumps({"content_hash": c.content_hash, "event_date": c.event_date.isoformat(), "channel": c.channel,
                                     "relationship_class": c.relationship_class, "style_pool": c.style_pool, "quotable": c.quotable,
                                     "vault_kinds": list(c.vault_kinds), "text": c.text, "thread": c.thread, "order": c.order}) + "\n"
                         for c in cands), encoding="utf-8")
    return p


def write_corpus(tmp: Path, cands: list[Candidate], *, dates: str = "event_date") -> Path:
    """The retrieval corpus (`retrieval_bench.Record` lines) over every Record: `event_date` and `ts`, `ts` only or no date.
    `ts` also lets `build_units` close an exchange at a 6-hour gap, as the live store's units do."""
    p = tmp / f"corpus-{dates}.jsonl"
    lines = []
    for c in cands:
        row = {"id": c.content_hash, "thread": c.thread, "author": "someone", "text": c.text, "order": c.order}
        if dates == "event_date":
            row["event_date"] = c.event_date.isoformat()
        if dates in ("event_date", "ts"):
            row["ts"] = c.event_date.timestamp()
        lines.append(json.dumps(row) + "\n")
    p.write_text("".join(lines), encoding="utf-8")
    return p


def build_world(tmp: Path, *, seed: int = 11, size: int = 60):
    """(candidates, frozen path, frozen sha, dev manifest path, dev sha, dev manifest dict, corpus path)."""
    cands = candidates()
    fm = frozen_manifest(cands)
    fpath, fsha = write_frozen(tmp, fm)
    s = devset.sample_anchors(cands, load_verified(fpath, fsha), seed=seed, size=size)
    dev = devset.build_dev_manifest(s, dev_queries(cands))
    dpath = tmp / "dev.json"
    dpath.write_bytes(canonical_bytes(dev.manifest))
    return cands, fpath, fsha, dpath, dev.sha256, dev.manifest, write_corpus(tmp, cands)


class SynonymEmbedder:
    """Knows that `<side>qN` (in a question) and `<side>dN` (in a Record) mean the same thing, for one side only
    ("dev" or "frz"); every other word is hashed per model. BM25 cannot make that link (different tokens)."""

    def __init__(self, name, side, dim=1024):
        self.name, self.side, self.dim = name, side, dim

    def _bucket(self, w):
        for kind in ("q", "d"):
            head = self.side + kind
            if w.startswith(head) and w[len(head):].isdigit():
                return zlib.crc32(f"syn{self.side}{w[len(head):]}".encode()) % self.dim
        return zlib.crc32((self.name + w).encode()) % self.dim

    def embed(self, texts, *, query):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, self._bucket(w)] += 3.0 if (w.startswith(self.side + "q") or w.startswith(self.side + "d")) else 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)
