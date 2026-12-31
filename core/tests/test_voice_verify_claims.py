"""Pure helpers of `scripts/modal_verify_claims.py`: the comparator, the full-scale sizing (fake tokenizer of known characters per token; the real
tokenizer is used on Modal), the runbook parsing. No torch, no GPU."""

from __future__ import annotations

import functools
from pathlib import Path

import pytest

from splinter.voice import verify_claims as vc

RUNBOOK = Path(__file__).resolve().parents[2] / "docs" / "runbooks" / "laptop-training.md"


def test_trim_pad_only_strips_the_tail():
    assert vc.trim_pad([5, 0, 7, 0, 0], 0) == [5, 0, 7]
    assert vc.trim_pad([0, 0], 0) == [] and vc.trim_pad([], 0) == []


def test_first_difference():
    assert vc.first_difference([1, 2, 3], [1, 2, 3]) is None
    assert vc.first_difference([1, 2, 3], [1, 9, 3]) == 1
    assert vc.first_difference([1, 2], [1, 2, 3]) == 2  # a strict prefix differs where the shorter ends
    assert vc.first_difference([], [4]) == 0 and vc.first_difference([], []) is None


def test_compare_ids_reports_per_prompt():
    r = vc.compare_ids([[1, 2], [3, 4, 5], [6]], [[1, 2], [3, 9, 5], [6, 7]])
    assert [p["match"] for p in r["per_prompt"]] == [True, False, False]
    assert [p["first_diff"] for p in r["per_prompt"]] == [None, 1, 1]
    assert (r["n_match"], r["n_prompts"], r["all_match"]) == (1, 3, False)
    assert r["per_prompt"][2]["len_a"] == 1 and r["per_prompt"][2]["len_b"] == 2
    assert vc.compare_ids([[1]], [[1]])["all_match"] is True
    with pytest.raises(ValueError):
        vc.compare_ids([[1]], [[1], [2]])


def test_approx_tokenizer_counts_the_end_token_as_one():
    assert vc.approx_count_tokens("abcd<|endoftext|>", 4.0) == 2
    assert vc.approx_count_tokens("a" * 9, 4.0) == 3


def test_size_turns_converges_and_never_returns_an_unmeasured_size():
    turns, tokens, trace = vc.size_turns(lambda t: 1000 * t + 7, 2_000_000, start=100)
    assert abs(tokens - 2_000_000) <= 20_000 and tokens == 1000 * turns + 7 and trace[-1]["turns"] == turns
    with pytest.raises(ValueError):  # a size function that never gets near the target
        vc.size_turns(lambda t: 5, 1_000_000, start=3, max_iter=3, tol=0.0001)


def test_closest_repeat():
    assert vc.closest_repeat({1: 30.0, 2: 52.0, 3: 73.0}, 60) == 2
    assert vc.closest_repeat({1: 30.0, 2: 90.0}, 60) == 1  # a tie goes to the lower repeat
    with pytest.raises(ValueError):
        vc.closest_repeat({})


@pytest.mark.parametrize("cpt", [3.0, 4.0, 4.5])
def test_full_scale_export_hits_the_target_with_a_fake_tokenizer(cpt):
    count = functools.partial(vc.approx_count_tokens, chars_per_token=cpt)
    s = vc.size_full_scale_export(count)
    assert abs(s["train_tokens"] - vc.TARGET_TRAIN_TOKENS) <= 0.011 * vc.TARGET_TRAIN_TOKENS
    assert 40 <= s["mean_tokens_per_example"] <= 80  # realistic per-message lengths, not maximal
    assert s["max_example_tokens"] < 200 and s["n_train"] > 20_000 and s["n_validation"] > 0
    rows = vc.export_rows(s["files"])
    assert sum(vc.example_tokens(rows, count)) == s["train_tokens"]  # the reported total is a count of the files returned
    small = [vc.size_full_scale_export(count, vc.TARGET_TRAIN_TOKENS // 10)["files"] for _ in range(2)]
    assert small[0] == small[1]  # deterministic, at every size


def test_extrapolation_is_plain_arithmetic():
    e = vc.extrapolate_epochs(1000.0, 20.0, 3)
    assert e["seconds"] == 3020.0 and e["hours"] == 0.84 and "3 x 1000.0" in e["formula"]


def test_runbook_gpu_command_is_found_and_its_fields_parsed():
    cmds = vc.extract_nvidia_smi_commands(RUNBOOK.read_text(encoding="utf-8"))
    assert len(cmds) == 1 and "-l 30" in cmds[0] and "$PRIV" in cmds[0]
    f = vc.query_fields(cmds[0])
    assert f[0] == "timestamp" and "clocks.max.sm" in f and f[-1] == "clocks_throttle_reasons.active"
    md = "```bash\nnvidia-smi\n```\n```bash\nnvidia-smi --query-gpu=a,b --format=csv\n```"
    assert vc.extract_nvidia_smi_commands(md) == ["nvidia-smi --query-gpu=a,b --format=csv"]


def test_help_excerpt_and_fix_for_a_renamed_field():
    text = '"timestamp"\n\nThe timestamp.\n\n"clocks_event_reasons.active"\n\nBitmask of\nactive reasons.\n\n"power.draw"\n\nWatts.\n'
    assert vc.help_excerpt(text, "clocks_event_reasons.active") == '"clocks_event_reasons.active": Bitmask of active reasons.'
    assert vc.help_excerpt(text, "clocks_throttle_reasons.active") is None
    cmd = "nvidia-smi --query-gpu=timestamp,clocks_throttle_reasons.active --format=csv -l 30"
    fixed, notes = vc.fix_rejected_fields(cmd, ["clocks_throttle_reasons.active"])
    assert "timestamp,clocks_event_reasons.active " in fixed and notes[0]["replaced_by"] == "clocks_event_reasons.active"
    same, notes = vc.fix_rejected_fields(cmd, ["timestamp"])  # no known alias: left in place, reported
    assert same == cmd and notes[0]["replaced_by"] is None
