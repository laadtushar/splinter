"""Writes queries.json (100 distinct synthetic messages) and corpus.txt (all messages, shuffled) next to itself.
Run with PYTHONPATH=core/src: python make_inputs.py <out_dir>"""
import json, random, sys, tempfile
from pathlib import Path

from splinter.synthetic import generate

out = Path(sys.argv[1])
texts = []
for seed in range(8):
    with tempfile.TemporaryDirectory() as d:
        texts += [m["text"] for m in generate(Path(d), seed=seed, counterparts=6, messages_per_chat=120)["messages"]]
distinct = sorted(set(texts))
rng = random.Random(0)
rng.shuffle(distinct)
(out / "queries.json").write_text(json.dumps(distinct[:100], ensure_ascii=False, indent=0), encoding="utf-8")
rng.shuffle(texts)
(out / "corpus.txt").write_text("\n".join(texts), encoding="utf-8")
