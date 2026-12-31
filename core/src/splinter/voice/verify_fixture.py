"""A synthetic training export and preference export for `scripts/modal_verify_voice.py`: invented text only, no real Record.

Pure functions, no torch, no clock, no network: the same arguments give the same bytes. The files are exactly what the real writers
produce, so the real trainer reads them with its own loaders (`voice.export.load_training_dir`, `voice.train.load_preference_dir`):

* `build_sft_export()` runs the real `voice.export.compare_with_test_set` and `build_manifest` over invented Records (the Owner's turns
  alternate with a Counterpart's, one thread per session, validation sessions in the last weeks before T), so `template_sha256`,
  the split, `loss_turns` and `examples_sha256` are the export's own;
* `build_preference_export()` writes `dpo.train.jsonl` and `dpo.validation.jsonl` (TRL preference rows) and a manifest that hashes
  them, as `feedback.export` does (`format_version` 1, `files`).

The chosen replies are short lower-case texts that end in a marker word, the rejected ones are formal: a pattern a few steps can pick
up, so a run shows a falling loss, which is all this fixture is for.
"""

from __future__ import annotations

import hashlib
import json
import random
import string
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..eval.testset import FrozenTestSet, manifest_hash
from .export import FLAGGED_FILE, OVERLAP_FILE, GrantScope, Settings, TrainRecord, build_manifest, compare_with_test_set, train_bytes
from .overlap import TestItem

T = datetime(2026, 3, 1, tzinfo=timezone.utc)
FACET = "general"
OWNER = "owner"
COUNTERPART = "Pseudonym-0001"
FROZEN_SHA = "f" * 64
DATA_VERSION = "synthetic-verify-v2"  # v2: no Owner message repeats another

_THINGS = ["lantern", "kettle", "bicycle", "umbrella", "notebook", "teapot", "backpack", "ladder", "compass", "blanket", "radio", "puzzle"]
_PLACES = ["the corner shop", "the old bridge", "the market", "the station", "the lake", "the library", "the garden", "the bakery"]
_OPENERS = ["did you see", "have you found", "can you bring", "where is", "do you still have", "who took", "are we taking"]
_OWNER_TAILS = ["yeah", "sure", "okay", "later", "noted", "fine"]
_OWNER_HEADS = ["got it", "on it", "not yet", "will do", "maybe", "give me a sec"]

PROMPTS = (
    "did you see the lantern near the old bridge",
    "can you bring the umbrella to the station",
    "where is the compass",
    "are we taking the ladder tomorrow",
    "who took the teapot from the kitchen",
    "have you found the notebook yet",
    "do you still have the blanket",
    "what time should we meet at the lake",
)


def _rid(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _counterpart_text(rng: random.Random, repeat: int = 1) -> str:
    return " ".join(f"{rng.choice(_OPENERS)} the {rng.choice(_THINGS)} near {rng.choice(_PLACES)}?" for _ in range(repeat))


def _made_up_word(rng: random.Random) -> str:
    return "".join(rng.choices(string.ascii_lowercase, k=8))


def _owner_text(rng: random.Random, repeat: int = 1) -> str:
    """Two made-up words in each sentence, so that no message repeats another: the export keeps only the first of those that do."""
    return " ".join(f"{rng.choice(_OWNER_HEADS)} the {_made_up_word(rng)} {rng.choice(_THINGS)} is at {rng.choice(_PLACES)} {_made_up_word(rng)}"
                    for _ in range(repeat))


def _records(rng: random.Random, n_train_sessions: int, n_val_sessions: int, turns: int, repeat: int = 1) -> list[TrainRecord]:
    out: list[TrainRecord] = []
    # Train sessions: one a day-triple, ending long before the validation window (the last 6 weeks before T).
    starts = [T - timedelta(weeks=26) + timedelta(days=3 * i) for i in range(n_train_sessions)]
    starts += [T - timedelta(weeks=3 - i) for i in range(n_val_sessions)]  # validation: 3, 2 and 1 weeks before T
    for s, start in enumerate(starts):
        thread = f"Thread-{s:04d}"
        for t in range(2 * turns):  # the Counterpart speaks, then the Owner answers
            who = COUNTERPART if t % 2 == 0 else OWNER
            text = _counterpart_text(rng, repeat) if who == COUNTERPART else _owner_text(rng, repeat)
            out.append(TrainRecord(_rid(f"verify-{s}-{t}"), start + timedelta(minutes=t), who, thread, text, "whatsapp", FACET, who == OWNER))
    return out


def build_sft_export(seed: int = 0, n_train_sessions: int = 20, n_val_sessions: int = 3, turns: int = 10, repeat: int = 1) -> dict[str, bytes]:
    """`{"train.jsonl", "manifest.json", "overlap.json", "overlap_flagged_items.txt"}` -> bytes: by default 200 train and 30 validation examples, one context turn each.
    `repeat` joins that many invented sentences per message, so examples reach the trainer's `max_seq_len` (memory at full length)."""
    rng = random.Random(seed)
    records = _records(rng, n_train_sessions, n_val_sessions, turns, repeat)
    frozen = FrozenTestSet([_rid("verify-sentinel-test-item")], sha256=FROZEN_SHA)
    grants = [GrantScope("g0", "active", (FACET,))]
    settings = Settings()
    items = [TestItem("manifest:0", "an invented test reply that no session holds", "friend", "style_pairwise")]
    ts, report, flagged = compare_with_test_set(records, grants, frozen, T, settings, items)
    manifest = build_manifest(ts, frozen_sha256=FROZEN_SHA, cutoff=T, settings=settings, data_version=DATA_VERSION)
    manifest["overlap_sha256"] = hashlib.sha256(report).hexdigest()
    return {"train.jsonl": train_bytes(ts.examples),
            "manifest.json": (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"),
            OVERLAP_FILE: report, FLAGGED_FILE: flagged}


def _rejected_text(rng: random.Random, repeat: int = 1) -> str:
    return " ".join(f"Certainly. I will look for the {rng.choice(_THINGS)} and report back to you shortly." for _ in range(repeat))


def _pair(rng: random.Random, repeat: int = 1) -> dict:
    prompt = [{"role": "user", "content": _counterpart_text(rng, repeat)}]
    if repeat == 1:
        chosen = f"{rng.choice(_OWNER_HEADS)} {rng.choice(_OWNER_TAILS)}"
    else:  # long pairs: the chosen reply is `repeat` invented Owner sentences, as in the long SFT examples
        chosen = _owner_text(rng, repeat)
    rejected = _rejected_text(rng, repeat)
    return {"prompt": prompt, "chosen": [{"role": "assistant", "content": chosen}], "rejected": [{"role": "assistant", "content": rejected}]}


def build_preference_export(seed: int = 1, n_train: int = 24, n_val: int = 6, repeat: int = 1) -> dict[str, bytes]:
    """`dpo.train.jsonl`, `dpo.validation.jsonl` and `manifest.json` in the layout `voice.train.load_preference_dir` reads.
    `repeat` joins that many invented sentences into the prompt and into each of the two completions, so a pair's prompt and
    completion reach the trainer's `max_seq_len` (DPO memory at full length). `repeat` 1 gives the short pairs of the first runs."""
    rng = random.Random(seed)

    def rows(n: int) -> bytes:
        return b"".join(json.dumps(_pair(rng, repeat), sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n" for _ in range(n))

    files = {"dpo.train.jsonl": rows(n_train), "dpo.validation.jsonl": rows(n_val)}
    manifest = {"format_version": 1, "synthetic": True, "frozen_manifest_sha256": FROZEN_SHA,
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())},
                "n_train": n_train, "n_validation": n_val, "repeat": repeat}
    files["manifest.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    return files


def write_files(files: Mapping[str, bytes], out_dir: Path) -> Path:
    """Write `files` into the new directory `out_dir` (parents made, nothing overwritten)."""
    out_dir.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (out_dir / name).write_bytes(data)
    return out_dir


def sha256_manifest(files: Mapping[str, bytes]) -> str:
    return manifest_hash(json.loads(files["manifest.json"]))
