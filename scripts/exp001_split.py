"""EXP-001 split: 800 train / 200 test by a seeded shuffle (seed 2026).

Input: the Adaption download of dataset 015f1983-5bb7-429c-ba7f-17ea597d6bc8 as JSONL.
Output: data/exp-001/{train,test}.jsonl with {"prompt", "completion"} per line.
Rows are first put in a fixed order (SHA-256 of each pair) so the result does not depend
on the order Adaption returns them in.

Run: python3 scripts/exp001_split.py <download.jsonl>   (standard library only)
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

SEED, N_TEST = 2026, 200
OUT = Path(__file__).resolve().parent.parent / "data" / "exp-001"


def line(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"


def main(src: str) -> None:
    rows = []
    for raw in Path(src).read_text(encoding="utf-8").splitlines():
        r = json.loads(raw)
        rows.append({"prompt": r["enhanced_prompt"], "completion": r["enhanced_completion"]})
    rows.sort(key=lambda r: hashlib.sha256(line(r).encode()).hexdigest())
    random.Random(SEED).shuffle(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", rows[:-N_TEST]), ("test", rows[-N_TEST:])):
        path = OUT / f"{name}.jsonl"
        path.write_text("".join(map(line, part)), encoding="utf-8")
        print(f"{name}: {len(part)} rows sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main(sys.argv[1])
