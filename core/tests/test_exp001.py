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
ARMS = list(x.ARMS)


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
    assert not hit("model.audio_tower.layers.0.self_attn.q_proj") and not hit("model.layers.1.linear_attn.in_proj_qkv")


def scores(level, spread=0.0):
    return [level + spread * ((i * 7) % 11 - 5) for i in range(x.N_TEST)]


def test_planted_winner_wins_and_overlap_is_the_tie_rule():
    assert x.decide({"qwen3": scores(20), "gemma3": scores(10, 0.5)})["chosen"] == "gemma3"
    assert x.decide({"qwen3": scores(10), "gemma3": scores(20)})["chosen"] == "qwen3"
    noisy = [20 + (15 if i % 2 else -15.2) for i in range(x.N_TEST)]  # mean just below, interval straddles 0
    tie = x.decide({"qwen3": scores(20), "gemma3": noisy})
    assert tie["chosen"] == "qwen3" and "tie rule" in tie["reason"]
    assert tie["vs_qwen3"]["gemma3"]["ci"][0] < 0 < tie["vs_qwen3"]["gemma3"]["ci"][1]


def test_several_winners_go_to_the_lowest_mean():
    out = x.decide({"qwen3": scores(20), "gemma4": scores(9, 0.5), "gemma3": scores(10, 0.5)})
    assert out["chosen"] == "gemma4" and "lowest mean" in out["reason"]


def fake_cell(winner, **extra):
    """The "winner" copies the references when adapted; every other reply is empty."""
    refs = [r["completion"] for r in x.load_split(DATA, "test")]

    def run(arm, seed):
        replies = refs if arm == winner and seed is not None else [""] * x.N_TEST
        return {"arm": arm, "seed": seed, "revision": x.ARMS[arm]["revision"], "test_sha256": x.DATA_SHA["test"],
                "replies": replies, "seconds": 1.0, "n_truncated": 0, "versions": {"transformers": "5.18.0"}} | extra

    return run


def smoke_pass(arm):
    return {"arm": arm, "does_not_fit": False, "cell_seconds_estimate": 600}


def test_smoke_then_run_reaches_the_decision_and_reruns_only_what_is_missing(tmp_path):
    english = frozenset("the you a party is ok party plan bro chill".split())
    runner.drive_smoke(smoke_pass, ARMS, tmp_path)
    runner.drive(fake_cell("gemma4"), ARMS, tmp_path, 100.0)
    out = x.analyse(tmp_path / "run", DATA, english)
    assert out["chosen"] == "gemma4" and out["results"]["lora"]["gemma4"]["mean_abs_cmi_diff"] == 0
    assert out["results"]["lora"]["gemma4"]["adapter_effect_pass"] and not out["results"]["lora"]["qwen3"]["adapter_effect_pass"]
    assert out["results"]["asis"]["qwen3"]["replies_empty"] == x.N_TEST and out["excluded_does_not_fit"] == []
    rows = (tmp_path / "run" / "scores.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == x.N_TEST * len(ARMS) * (len(x.SEEDS) + 1)

    calls = []
    (tmp_path / "run" / "qwen3__seed1.json").unlink()
    cell = fake_cell("gemma4")
    runner.drive(lambda a, s: calls.append((a, s)) or cell(a, s), ARMS, tmp_path, 100.0)
    assert calls == [("qwen3", 1)]


def test_no_decision_while_an_arm_is_missing_and_only_a_memory_failure_excludes_one(tmp_path):
    runner.drive_smoke(lambda a: {"does_not_fit": True} if a == "gemma4" else smoke_pass(a), ARMS, tmp_path)
    runner.drive(fake_cell("qwen35"), ["qwen3", "qwen35", "gemma4"], tmp_path, 100.0)
    with pytest.raises(x.Exp001Error, match="gemma3__asis"):  # gemma3 is planned and has not run
        x.analyse(tmp_path / "run", DATA, EN)
    runner.drive(fake_cell("qwen35"), ["gemma3"], tmp_path, 100.0)
    assert x.analyse(tmp_path / "run", DATA, EN)["excluded_does_not_fit"] == ["gemma4"]
    (tmp_path / "run" / x.excluded_name("qwen3")).write_text("{}")
    with pytest.raises(x.Exp001Error, match="qwen3 is excluded"):
        x.analyse(tmp_path / "run", DATA, EN)


def test_a_short_cell_a_wrong_revision_and_other_versions_are_refused(tmp_path):
    runner.drive_smoke(smoke_pass, ARMS, tmp_path)
    runner.drive(fake_cell("qwen3"), ARMS, tmp_path, 100.0)
    path = tmp_path / "run" / "gemma3__seed0.json"
    good = json.loads(path.read_text(encoding="utf-8"))
    for bad in ({"replies": good["replies"][:-1]}, {"revision": "main"}, {"versions": {"transformers": "5.19.0"}}):
        path.write_text(json.dumps(good | bad), encoding="utf-8")
        with pytest.raises(x.Exp001Error):
            x.analyse(tmp_path / "run", DATA, EN)


def test_runner_needs_a_smoke_run_stops_at_max_usd_and_skips_a_failing_arm(tmp_path, capsys):
    def boom(arm, seed):
        raise RuntimeError("boom")

    runner.drive(boom, ARMS, tmp_path, 100.0)
    assert "run `smoke` first" in capsys.readouterr().out
    runner.drive_smoke(smoke_pass, ARMS, tmp_path)
    ticks = iter(range(0, 10**6, 600))  # every cell takes 600 s, about USD 0.24
    runner.drive(fake_cell("qwen3"), ARMS, tmp_path, 0.5, clock=lambda: next(ticks))
    assert "--max-usd" in capsys.readouterr().out and len(list((tmp_path / "run").glob("*.json"))) == 2
    runner.drive(boom, ["qwen35", "gemma4"], tmp_path, 100.0)
    out = capsys.readouterr().out
    assert "skipping the rest of qwen35" in out and "skipping the rest of gemma4" in out
