"""EXP-001 on the CPU: the metric, the registered rule and the one-command runner with a fake GPU cell. Invented text only."""

import json
import re
import sys
from pathlib import Path

import pytest

from splinter.eval import exp001 as x

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import modal_exp001 as runner  # noqa: E402

DATA = ROOT / "data" / "exp-001"
EN = frozenset("the you are a party see is to me ok then late bring food".split())
ARMS, SEEDS = ["qwen3", "gemma3"], [0, 1]


def test_cmi_is_das_and_gamback_over_tagged_words():
    assert x.cmi("kal party hai yaar", EN) == pytest.approx(25.0)  # hi 3, en 1
    assert x.cmi("see you then", EN) == 0 and x.cmi("kal milte hain", EN) == 0 and x.cmi("🎉 42 !!", EN) == 0
    assert x.tags("to Rohan the hai", EN) == ["hi"]  # shared spellings and names carry no language
    assert x.english_drift("see you then, bring food", "kal milte hain ok", EN) is True
    assert x.english_drift("kal party", "see you then", EN) is None


def test_data_is_the_registered_split(tmp_path):
    assert len(x.load_split(DATA, "train")) == 800 and len(x.load_split(DATA, "test")) == x.N_TEST
    (tmp_path / "test.jsonl").write_bytes((DATA / "test.jsonl").read_bytes() + b"\n")
    with pytest.raises(x.Exp001Error):
        x.load_split(tmp_path, "test")


def test_loss_is_on_the_completion_and_end_token_only():
    class Tok:
        eos_token_id = 99

        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": ([2] if add_special_tokens else []) + [len(w) for w in text.split()]}

    ids, labels = x.example_ids(Tok(), "aa bbb", "cccc")
    assert ids == [2, 2, 3, 4, 99] and labels == [-100, -100, -100, 4, 99]


def test_lora_targets_skip_the_vision_tower_and_the_output_head():
    hit = lambda n: bool(re.fullmatch(x.LORA_TARGETS, n))  # noqa: E731
    assert hit("model.layers.0.self_attn.q_proj") and hit("model.language_model.layers.3.mlp.gate_proj")
    assert not hit("model.vision_tower.encoder.layers.0.self_attn.q_proj") and not hit("lm_head")


def scores(level, spread=0.0):
    return [level + spread * ((i * 7) % 11 - 5) for i in range(x.N_TEST)]


def test_planted_winner_wins_and_overlap_is_the_tie_rule():
    assert x.decide({"qwen3": scores(20), "gemma3": scores(10, 0.5)})["chosen"] == "gemma3"
    assert x.decide({"qwen3": scores(10), "gemma3": scores(20)})["chosen"] == "qwen3"
    noisy = [20 + (15 if i % 2 else -15.2) for i in range(x.N_TEST)]  # mean just below, interval straddles 0
    tie = x.decide({"qwen3": scores(20), "gemma3": noisy})
    assert tie["chosen"] == "qwen3" and "tie rule" in tie["reason"]
    assert tie["vs_qwen3"]["gemma3"]["ci"][0] < 0 < tie["vs_qwen3"]["gemma3"]["ci"][1]


def test_two_winners_that_tie_go_to_better_serving_support():
    out = x.decide({"qwen3": scores(20), "gemma4": scores(10, 0.5), "gemma3": scores(10, 0.5)})
    assert out["chosen"] == "gemma3" and "serving" in out["reason"]


def fake_cell(winner):
    """The "winner" copies the references when adapted; every other reply is empty."""
    refs = [r["completion"] for r in x.load_split(DATA, "test")]

    def run(arm, seed):
        replies = refs if arm == winner and seed is not None else [""] * x.N_TEST
        return {"arm": arm, "seed": seed, "revision": x.ARMS[arm]["revision"], "test_sha256": x.DATA_SHA["test"],
                "replies": replies, "seconds": 1.0, "n_truncated": 0}

    return run


def test_one_command_reaches_the_decision_and_reruns_only_what_is_missing(tmp_path):
    english = frozenset("the you a party is ok party plan bro chill".split())
    out = runner.drive(fake_cell("gemma3"), ARMS, SEEDS, tmp_path, 5.0, english=english)
    assert out["chosen"] == "gemma3" and out["results"]["lora"]["gemma3"]["mean_abs_cmi_diff"] == 0
    assert out["results"]["lora"]["gemma3"]["adapter_effect_pass"] and not out["results"]["lora"]["qwen3"]["adapter_effect_pass"]
    rows = (tmp_path / "scores.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == x.N_TEST * len(ARMS) * (len(SEEDS) + 1)

    calls = []
    (tmp_path / "qwen3__seed1.json").unlink()
    cell = fake_cell("gemma3")
    runner.drive(lambda a, s: calls.append((a, s)) or cell(a, s), ARMS, SEEDS, tmp_path, 5.0, english=english)
    assert calls == [("qwen3", 1)]


@pytest.mark.parametrize("gone", ["gemma3__asis.json", "gemma3__seed1.json", "qwen3__seed0.json"])
def test_a_missing_cell_is_refused(tmp_path, gone):
    runner.drive(fake_cell("qwen3"), ARMS, SEEDS, tmp_path, 5.0, english=EN)
    (tmp_path / gone).unlink()
    with pytest.raises(x.Exp001Error, match=gone):
        x.analyse(tmp_path, DATA, EN)


def test_a_missing_arm_no_seed_a_short_cell_and_a_wrong_revision_are_refused(tmp_path):
    for arms, seeds in ((["qwen3"], [0]), (ARMS, []), (ARMS, [0, 0])):
        with pytest.raises(x.Exp001Error):
            x.check_plan(arms, seeds)
    runner.drive(fake_cell("qwen3"), ARMS, [0], tmp_path, 5.0, english=EN)
    path = tmp_path / "gemma3__seed0.json"
    good = json.loads(path.read_text(encoding="utf-8"))
    for bad in ({"replies": good["replies"][:-1]}, {"revision": "main"}):
        path.write_text(json.dumps(good | bad), encoding="utf-8")
        with pytest.raises(x.Exp001Error):
            x.analyse(tmp_path, DATA, EN)


def test_runner_refuses_an_unloadable_arm_and_an_estimate_over_the_cap(tmp_path, capsys):
    with pytest.raises(x.Exp001Error, match="4.57.6"):
        runner.plan([*ARMS, "qwen35"], [0], tmp_path)
    with pytest.raises(x.Exp001Error, match="max-usd"):
        runner.drive(None, ARMS, [0, 1, 2, 3, 4], tmp_path, 1.0, english=EN)
    assert runner.drive(None, ARMS, [0], tmp_path / "dry", 5.0, dry_run=True) is None and not (tmp_path / "dry").exists()
