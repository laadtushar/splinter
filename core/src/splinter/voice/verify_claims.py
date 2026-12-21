"""Pure helpers for `scripts/modal_verify_claims.py`: comparing generated token ids, sizing the full-scale synthetic export and reading the
runbook's GPU-monitor command. No torch, no clock, no network, so each helper is unit-tested (`tests/test_voice_verify_claims.py`).

Nothing here reads real text: the only text it handles is the invented text of `verify_fixture`.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence

from . import render

# --- comparing generations ---------------------------------------------------------------------------------------------------


def trim_pad(ids: Sequence[int], pad_id: int) -> list[int]:
    """`ids` without its trailing `pad_id` tokens. A batched `generate` pads a finished sequence with the pad token to the longest one in
    the batch; a batch-1 `generate` stops at the end marker. Trimming both the same way makes their token lists comparable (an end-of-text
    token that doubles as the pad token goes in both cases, so it never makes a difference)."""
    out = [int(t) for t in ids]
    while out and out[-1] == pad_id:
        out.pop()
    return out


def first_difference(a: Sequence[int], b: Sequence[int]) -> int | None:
    """The first position where `a` and `b` differ, or None when they are equal. When one is a strict prefix of the other, the position is
    the length of the shorter (the first position that exists in only one)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare_ids(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> dict:
    """Per prompt: exact match, first differing position and both lengths. `a` and `b` are one token list per prompt, in prompt order."""
    if len(a) != len(b):
        raise ValueError(f"cannot compare {len(a)} generations with {len(b)}")
    per = []
    for x, y in zip(a, b):
        d = first_difference(x, y)
        per.append({"match": d is None, "first_diff": d, "len_a": len(x), "len_b": len(y)})
    n = sum(p["match"] for p in per)
    return {"all_match": n == len(per), "n_match": n, "n_prompts": len(per), "per_prompt": per}


# --- sizing the full-scale export --------------------------------------------------------------------------------------------

TARGET_TRAIN_TOKENS = 1_800_000  # training-protocol section 4: 30k messages x ~60 tokens, one turn of context, per epoch
TARGET_TOKENS_PER_EXAMPLE = 60
TRAIN_SESSIONS = 20  # the fixture's default: 20 train sessions, then `turns` examples per session (validation: 3 sessions of the same length)


def approx_count_tokens(text: str, chars_per_token: float = 4.0) -> int:
    """A stand-in tokenizer of KNOWN characters per token: each marker of the template (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) is one token, everything else is
    `chars_per_token` characters per token (rounded up). Used by the tests and `--dry-run`; the Modal check uses the base model's real tokenizer."""
    counts = {m: text.count(m) for m in (render.IM_START, render.IM_END, render.REPLY_END)}
    rest = len(text) - sum(n * len(m) for m, n in counts.items())
    return sum(counts.values()) + math.ceil(rest / chars_per_token)


def example_tokens(rows: Sequence[Mapping], count_text: Callable[[str], int], split: str = "train") -> list[int]:
    """The token count of each `split` example as the trainer sees it: the ChatML text of its messages (template included)."""
    return [count_text(render.render_chatml(r["messages"], r["loss_turns"])[0]) for r in rows if r["split"] == split]


def export_rows(files: Mapping[str, bytes]) -> list[dict]:
    return [json.loads(line) for line in files["train.jsonl"].decode("utf-8").splitlines() if line.strip()]


def closest_repeat(mean_tokens: Mapping[int, float], goal: float = TARGET_TOKENS_PER_EXAMPLE) -> int:
    """The sentences-per-message `repeat` whose mean tokens per example is nearest `goal` (the lower repeat on a tie)."""
    if not mean_tokens:
        raise ValueError("no repeat to choose from")
    return min(sorted(mean_tokens), key=lambda r: abs(mean_tokens[r] - goal))


def size_turns(train_tokens: Callable[[int], int], target: int = TARGET_TRAIN_TOKENS, *, start: int = 100, tol: float = 0.01,
               max_iter: int = 6) -> tuple[int, int, list[dict]]:
    """Find `turns` (examples per session) whose export has about `target` train tokens. `train_tokens(turns)` builds the export and counts
    its train tokens. Proportional steps from `start`; stops within `tol` of the target. Returns `(turns, tokens, trace)`; raises when the
    target is not reached in `max_iter` builds (it never returns a size it did not measure)."""
    turns, trace = max(1, int(start)), []
    for _ in range(max_iter):
        tokens = int(train_tokens(turns))
        trace.append({"turns": turns, "train_tokens": tokens})
        if tokens > 0 and abs(tokens - target) <= tol * target:
            return turns, tokens, trace
        if tokens <= 0:
            raise ValueError("the export has no train tokens")
        nxt = max(1, round(turns * target / tokens))
        if nxt == turns:  # cannot get closer in whole turns
            return turns, tokens, trace
        turns = nxt
    raise ValueError(f"size_turns did not reach {target} +/- {tol:.0%} in {max_iter} builds: {trace}")


def size_full_scale_export(count_text: Callable[[str], int], target: int = TARGET_TRAIN_TOKENS, *, goal: float = TARGET_TOKENS_PER_EXAMPLE,
                           repeats: Sequence[int] = (1, 2, 3, 4), seed: int = 0) -> dict:
    """Build the synthetic SFT export for one epoch of about `target` train tokens with realistic (not maximal) examples.
    1. a probe export per candidate `repeat` gives the mean tokens per example; the repeat nearest `goal` is chosen;
    2. `size_turns` finds the examples-per-session count that gives `target` train tokens.
    `count_text` is the tokenizer: the real one on Modal, a fake of known characters per token in the tests and the dry run.
    Returns `{"files", "repeat", "turns", "train_tokens", "n_train", "n_validation", "mean_tokens_per_example", "max_example_tokens", "trace"}`."""
    from .verify_fixture import build_sft_export  # here, not at the top: it reaches eval.testset -> privacy (presidio), which the
    # machine that only launches `modal run` does not have; the parsing and comparison helpers above must import there
    means = {}
    for r in repeats:
        toks = example_tokens(export_rows(build_sft_export(seed=seed, n_train_sessions=TRAIN_SESSIONS, turns=3, repeat=r)), count_text)
        means[r] = sum(toks) / len(toks)
    repeat = closest_repeat(means, goal)

    def build(turns: int) -> dict[str, bytes]:
        return build_sft_export(seed=seed, n_train_sessions=TRAIN_SESSIONS, turns=turns, repeat=repeat)

    turns, tokens, trace = size_turns(lambda t: sum(example_tokens(export_rows(build(t)), count_text)), target)
    files = build(turns)
    rows = export_rows(files)
    train, val = example_tokens(rows, count_text), example_tokens(rows, count_text, "validation")
    return {"files": files, "repeat": repeat, "turns": turns, "train_tokens": sum(train), "n_train": len(train), "n_validation": len(val),
            "mean_tokens_per_example": round(sum(train) / len(train), 2), "max_example_tokens": max(train), "validation_tokens": sum(val),
            "probe_mean_tokens_by_repeat": {str(k): round(v, 2) for k, v in means.items()}, "trace": trace}


def extrapolate_epochs(epoch_train_s: float, load_s: float, epochs: int = 3) -> dict:
    """Arithmetic only: `epochs` x one measured epoch's train time (validation included) + one model load. Not a measurement of a 3-epoch run."""
    total = epoch_train_s * epochs + load_s
    return {"epochs": epochs, "seconds": round(total, 1), "hours": round(total / 3600, 2),
            "formula": f"{epochs} x {epoch_train_s:.1f} s (one epoch incl. validation) + {load_s:.1f} s (model load)"}


# --- the runbook's GPU monitor command ---------------------------------------------------------------------------------------

_FENCE = re.compile(r"```[a-z]*\n(.*?)```", re.S)
HELP_QUERY_ALIASES = {"clocks_throttle_reasons.active": "clocks_event_reasons.active", "clocks_event_reasons.active": "clocks_throttle_reasons.active"}


def extract_nvidia_smi_commands(markdown: str, needle: str = "--query-gpu") -> list[str]:
    """Every fenced-code line of `markdown` that runs `nvidia-smi` with `needle`, exactly as written (the runbook's own text)."""
    out = []
    for block in _FENCE.findall(markdown):
        for line in block.splitlines():
            if line.strip().startswith("nvidia-smi") and needle in line:
                out.append(line.strip())
    return out


def query_fields(command: str) -> list[str]:
    """The `--query-gpu=a,b,c` fields of an nvidia-smi command line."""
    m = re.search(r"--query-gpu=(\S+)", command)
    return m.group(1).split(",") if m else []


def help_excerpt(help_text: str, field: str, limit: int = 600) -> str | None:
    """The entry for `field` in `nvidia-smi --help-query-gpu` output: its quoted heading line and the lines under it up to the next
    heading. None when the field has no entry."""
    lines = help_text.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == f'"{field}"':
            body = []
            for nxt in lines[i + 1:]:
                if re.fullmatch(r'"[a-z0-9_.]+"', nxt.strip()):
                    break
                body.append(nxt.strip())
            text = " ".join(x for x in body if x)
            return f'"{field}": {text}'[:limit]
    return None


def fix_rejected_fields(command: str, rejected: Sequence[str]) -> tuple[str, list[dict]]:
    """`command` with each rejected field that has a known alias swapped for it. Returns `(fixed command, [{field, replaced_by}])`; a rejected
    field with no alias is left in place and listed with `replaced_by` None (the command stays broken and the report says so)."""
    fixed, notes = command, []
    for f in rejected:
        alias = HELP_QUERY_ALIASES.get(f)
        notes.append({"field": f, "replaced_by": alias})
        if alias:
            fixed = re.sub(rf"(?<=[=,]){re.escape(f)}(?=[,\s]|$)", alias, fixed)
    return fixed, notes
