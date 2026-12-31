"""Decision arm A0 and H5b (#154): the base model with its sealed bio and nothing else, its refusals, and E0 against A0 and the majority
class. No database and no model; invented text only."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from elicitation_fixtures import AS_OF, bank_files
from splinter.eval import arm_a0
from splinter.eval import decision_runner as dr
from splinter.eval import decisions as d
from splinter.eval import elicitation_arms as ea
from splinter.twin.prompts import BundledPromptTemplates
from splinter.voice import generate as vg
from test_arm_a0 import GOOD_BIO, sealed_bio
from test_eval_decisions import _files


class FakeText:
    def __init__(self):
        self.prompts, self.scored, self.sampled = [], [], 0

    def complete(self, prompt, *, max_new_tokens, temperature, top_p, seed, stop):
        if max_new_tokens == dr.SAMPLE_TOKENS:
            self.sampled += 1
        else:
            self.prompts.append(prompt)
        return vg.Completion("B. invented reason<|endoftext|>", 11, 5)

    def next_token_probs(self, prompt, tokens):
        self.scored.append(prompt)
        return [0.6, 0.2]


def ctx_for(bio, adapter=None, text=None):
    gen = vg.LocalGenerator("/models/Qwen3-4B-Base", adapter, backend=text or FakeText())
    return ea.build_arm("A0", SimpleNamespace(config=SimpleNamespace(owner_id="o"), generator=gen, templates=BundledPromptTemplates()), bio=bio)


def run(tmp_path, ctx):
    f = bank_files(tmp_path)
    items, sha = dr.load_items(f.items, f.items_sha)
    backend = dr.ArmDecisionBackend(ctx, SimpleNamespace(grant_id=None))
    backend.preflight(AS_OF)
    out = tmp_path / "a0.jsonl"
    return dr.run_decisions(items, out, backend=backend, items_sha256=sha, as_of=AS_OF, run_id="r", code_version="c"), out, items


def test_a0_sends_the_bio_the_as_of_and_the_decision_message_and_records_them(tmp_path):
    bio, _ = sealed_bio(tmp_path, t="2025-12")
    text = FakeText()
    summary, out, items = run(tmp_path, ctx_for(bio, text=text))
    assert summary.written == 3 and summary.failed == 0 and text.sampled == 15 and len(text.scored) == 6
    system = arm_a0.system_text(bio, AS_OF, arm_a0.DECISION_INSTRUCTION)
    assert system.endswith("As-of date: 2026-01-15\n\nDescription:\n" + GOOD_BIO) and arm_a0.INSTRUCTION not in system
    message = dr.render_decision(BundledPromptTemplates().get("o", "decision").text, items[0])
    assert text.prompts[0] == vg.render_prompt([{"type": "text", "text": system}], [{"role": "user", "content": message}])
    for r in dr.load_rows(out):
        assert r["generator"]["adapter_sha256"] is None and r["choice"] == "B" and r["p_a"] == pytest.approx(0.5) and r["samples"] == ["B"] * 5
        assert r["context"]["bio_sha256"] == bio.sha256 and r["context"]["instruction_sha256"] == arm_a0.DECISION_INSTRUCTION_SHA256
        assert "turn_id" not in r


def test_a_results_file_of_another_bio_is_not_resumed(tmp_path):
    bio, _ = sealed_bio(tmp_path, t="2025-12")
    run(tmp_path, ctx_for(bio))
    other, _ = sealed_bio(tmp_path, text="They are loud.", t="2025-12", name="other.txt")
    with pytest.raises(dr.DecisionRunnerError, match="another bio"):
        run(tmp_path, ctx_for(other))


def test_a0_refuses_an_adapter_a_missing_or_wrong_bio_and_an_as_of_before_its_cutoff(tmp_path):
    bio, path = sealed_bio(tmp_path, t="2025-12")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"synthetic")
    with pytest.raises(dr.DecisionRunnerError, match="takes no adapter"):
        dr.ArmDecisionBackend(ctx_for(bio, adapter=str(adapter)), SimpleNamespace(grant_id=None))
    with pytest.raises(ea.ArmError, match="needs the sealed bio"):
        ctx_for(None)
    args = SimpleNamespace(clen_seed=1, bio=path, expect_bio_sha256=bio.sha256)
    assert ea.load_arm_inputs(args, "A0", "o").bio == bio
    with pytest.raises(ea.ArmError, match="does not hash"):
        ea.load_arm_inputs(SimpleNamespace(clen_seed=1, bio=path, expect_bio_sha256="0" * 64), "A0", "o")
    with pytest.raises(ea.ArmError, match="needs --expect-bio-sha256"):
        ea.load_arm_inputs(SimpleNamespace(clen_seed=1, bio=path, expect_bio_sha256=None), "A0", "o")
    late, _ = sealed_bio(tmp_path, t="2026-06", name="late.txt")
    with pytest.raises(ea.ArmError, match="before the bio's cutoff"):
        ea.check_as_of(ea.ArmInputs(bio=late), AS_OF)


@pytest.mark.parametrize("arm, extra, why", [("A0", ["--adapter", "a3"], "takes no --adapter"), ("E0", [], "arm E0 needs --adapter")])
def test_the_cli_refuses_an_adapter_for_a0_and_none_for_the_others(tmp_path, capsys, arm, extra, why):
    argv = ["run", "--arm", arm, "--items", "i", "--expect-items-sha256", "x", "--freeze-manifest", "m", "--expect-freeze-sha256", "x",
            "--owner-id", "o", "--claims-json", "c", "--as-of", AS_OF.isoformat(), "--out", str(tmp_path / "o.jsonl"),
            "--base-model", "/models/base", *extra]
    assert dr.main(argv, service_factory=lambda *a: pytest.fail("a model was loaded")) == 2
    assert why in capsys.readouterr().err


# --- H5b ------------------------------------------------------------------------------------------------------------------

def _bank(a: int = 100, b: int = 60, unstable: int = 40) -> d.Bank:
    """`a` stable items answered A, `b` stable answered B, and `unstable` ones (A then B)."""
    pairs = [("A", "A")] * a + [("B", "B")] * b + [("A", "B")] * unstable
    items = {f"s{k:03d}": d.Item(f"s{k:03d}", "value_pair", True, "neither") for k in range(len(pairs))}
    return d.Bank(items, {i: d.Answer(*p) for i, p in zip(items, pairs)})


def _right(bank: d.Bank, n: int) -> dict[str, d.Reply]:
    """The Owner's wave-1 letter on the first `n` items, the other letter elsewhere."""
    return {i: d.Reply(a.w1 if k < n else {"A": "B", "B": "A"}[a.w1]) for k, (i, a) in enumerate(bank.answers.items())}


def test_h5b_takes_the_larger_p_of_the_two_comparisons_on_stable_items():
    bank = _bank()
    bank.replies = {"E0": _right(bank, 130), "A0": _right(bank, 80)}
    r = d.score(bank)
    t = r["h5b_test"]
    assert (t["vs_A0"]["n"], t["vs_A0"]["better_only"], t["vs_A0"]["other_only"]) == (160, 50, 0)
    # the majority is A (100 of 160): E0 alone is right on 30 B items, the majority alone on none
    assert t["vs_majority"]["letter"] == "A" and (t["vs_majority"]["better_only"], t["vs_majority"]["other_only"]) == (30, 0)
    assert t["p_one_sided"] == t["vs_majority"]["p_one_sided"] == pytest.approx(0.5 ** 30)
    assert t["p_one_sided"] > t["vs_A0"]["p_one_sided"]
    assert r["secondary_family_input"] == {"H5b": t["p_one_sided"], "H6a": 1.0, "H6b": 1.0} and "h6_tests" not in r


def test_h5b_fails_when_e0_beats_a0_but_not_the_majority():
    bank = _bank()
    bank.replies = {"E0": _right(bank, 100), "A0": _right(bank, 20)}
    t = d.score(bank)["h5b_test"]
    assert t["vs_A0"]["p_one_sided"] < 0.001 and t["vs_majority"]["difference"] == 0 and t["p_one_sided"] == 1.0


def test_the_majority_class_is_counted_on_the_stable_items_and_a_tie_takes_a():
    for a, b, unstable, want in ((50, 60, 40, "B"), (60, 60, 0, "A")):  # over all items the first would be A
        bank = _bank(a, b, unstable)
        bank.replies = {"E0": _right(bank, 10), "A0": _right(bank, 10)}
        assert d.score(bank)["h5b_test"]["vs_majority"]["letter"] == want


@pytest.mark.parametrize("arms, missing", [(("E0",), "A0"), (("A0",), "E0"), ((), "E0 and A0")])
def test_h5b_without_e0_or_a0_is_unscored_at_p_one(arms, missing):
    bank = _bank()
    bank.replies = {a: _right(bank, 100) for a in arms}
    r = d.score(bank)
    assert r["h5b_test"]["scored"] is False and r["h5b_test"]["reason"] == f"no reply file for {missing}"
    assert r["secondary_family_input"] == {"H5b": 1.0, "H6a": 1.0, "H6b": 1.0}


def test_the_cli_seals_a0_like_any_arm_and_prints_h5b(tmp_path, capsys):
    bank = _bank()
    bank.replies = {"E0": _right(bank, 130), "A0": _right(bank, 80)}
    f = _files(tmp_path, bank)
    reps = ["--replies", f"E0={f['E0']}", "--replies", f"A0={f['A0']}"]
    assert d.main(["seal", *reps, "--out", str(tmp_path / "seal.json")]) == 0
    assert set(json.loads((tmp_path / "seal.json").read_text())) == {"sealed_replies"}
    capsys.readouterr()
    assert d.main(["score", "--seal", str(tmp_path / "seal.json"), "--items", str(f["items"]), "--answers", str(f["answers"]), *reps,
                   "--report-out", str(tmp_path / "r.json")]) == 0
    assert json.loads(capsys.readouterr().out)["secondary_family_input"]["H5b"] == pytest.approx(0.5 ** 30)


def test_seal_refuses_arms_generated_with_another_base_or_decoding(tmp_path):
    def file(arm, **gen):
        p = tmp_path / f"{arm}.jsonl"
        base = {"model_id": f"local/{arm}", "adapter_sha256": arm, "base_model_revision": "r1", "temperature": 0.7}
        p.write_text(json.dumps({"id": "s1", "choice": "A", "generator": base | gen}) + "\n", encoding="utf-8")
        return p

    e0 = file("E0")
    assert set(d.seal({"E0": e0, "A0": file("A0", adapter_sha256=None)})["sealed_replies"]) == {"E0", "A0"}
    for key, value in (("base_model_revision", "r2"), ("temperature", 0.0), ("load_in_4bit", True)):
        with pytest.raises(d.DecisionsError, match=f"E0 and A0 .*{key}"):
            d.seal({"E0": e0, "A0": file("A0", **{key: value})})
