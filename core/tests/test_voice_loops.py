"""The training loops themselves (`voice.train.TorchBackend`): what is learned, in which direction, and what the seed decides. The
expected values are computed here, from the model's own logits, never read from the run's report."""

from __future__ import annotations

import pytest

from voice_tiny import VOCAB, Characters, need_torch, tiny

torch, peft, transformers = need_torch()

from splinter.voice import train as tr  # noqa: E402
from splinter.voice.render import IGNORE  # noqa: E402

SFT_ROWS = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}], "loss_turns": [1]}
            for q, a in (("hi", "yo"), ("lunch?", "not today, sorry about that"), ("you ok", "ya"), ("when", "after six, by the station"))]


def pair(q, chosen, rejected):
    return {"prompt": [{"role": "user", "content": q}], "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}]}


DPO_ROWS = [pair("tea or coffee", "A.", "B."), pair("stay or go", "B.", "A."), pair("how are you", "all good", "I am fine."),
            pair("coming?", "ya on my way", "Yes, I will attend.")]


def fresh():
    model = tiny(torch, transformers, VOCAB)
    torch.manual_seed(1)
    return peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules="all-linear", bias="none",
                                                      task_type="CAUSAL_LM"))


class OnCpu(tr.TorchBackend):
    """The same start whatever the seed, so a difference between two seeds is the order of the rows."""

    def _load(self, cfg, init_adapter):
        self.model = fresh()
        return torch, Characters(), self.model, None


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(torch, "autocast", lambda *a, **k: torch.enable_grad() if torch.is_grad_enabled() else torch.no_grad())
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)


def run(stage, cfg, tmp_path, train, val=()):
    b = OnCpu()
    tmp_path.mkdir(exist_ok=True)
    return b, b.train(tr.Job(stage, cfg, list(train), list(val), tmp_path))


def logp(model, messages, letter=False):
    """The log-probability of the last message (of its first token alone with `letter`), one token at a time."""
    ids, labels, _ = tr.TorchBackend._encode(Characters(), messages, [len(messages) - 1], 512)
    at = [n for n, t in enumerate(labels) if t != IGNORE][: 1 if letter else None]
    with torch.no_grad():
        lp = torch.log_softmax(model.eval()(input_ids=torch.tensor([ids])).logits[0], dim=-1)
    return sum(lp[n - 1, ids[n]].item() for n in at), len(at)


def weights(model):
    return torch.cat([p.detach().flatten() for n, p in model.named_parameters() if "lora_" in n])


def test_a_step_follows_the_mean_loss_per_target_token_of_its_whole_group(tmp_path, monkeypatch):
    """However a group is cut into micro-batches, a long reply weighs as much per token as a short one."""
    seen = []
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda params, norm: seen.append(torch.cat([p.grad.flatten().clone() for p in params])))
    for size, accum in ((4, 1), (1, 4), (2, 2)):
        run("sft", tr.SftConfig(batch_size=size, grad_accum=accum, epochs=1), tmp_path, SFT_ROWS, SFT_ROWS)
    model = fresh()
    rows = [tr.TorchBackend._encode(Characters(), r["messages"], r["loss_turns"], 512)[:2] for r in SFT_ROWS]
    total, n = 0.0, 0
    for ids, labels in rows:
        lp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0], dim=-1)
        at = [i for i, t in enumerate(labels) if t != IGNORE]
        total, n = total - sum(lp[i - 1, ids[i]] for i in at), n + len(at)
    (total / n).backward()
    want = torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])
    assert len(seen) == 3 and want.abs().max() > 1e-3
    for got in seen:
        assert torch.allclose(got, want, atol=1e-5)


def test_the_style_stage_makes_the_owners_replies_more_likely(tmp_path):
    b, out = run("sft", tr.SftConfig(batch_size=2, grad_accum=1, epochs=5, learning_rate=5e-3), tmp_path, SFT_ROWS, SFT_ROWS)
    start = fresh()
    for r in SFT_ROWS:
        assert logp(b.model, r["messages"])[0] > logp(start, r["messages"])[0] + 1
    nll, n = (sum(x) for x in zip(*(logp(b.model, r["messages"]) for r in SFT_ROWS), strict=True))
    assert out.epochs[-1]["val_loss"] == pytest.approx(-nll / n, rel=1e-4)


def test_the_preference_stage_moves_towards_the_chosen_side(tmp_path):
    """Read from the trained weights: the run's own accuracy would read 1.0 with the sign turned round as well."""
    b, out = run("dpo", tr.DpoConfig(batch_size=2, grad_accum=1, epochs=14, learning_rate=1e-2), tmp_path, DPO_ROWS, DPO_ROWS)
    start = fresh()

    def margin(model, r):
        letter = r["chosen"][0]["content"] in ("A.", "B.")
        return logp(model, [*r["prompt"], r["chosen"][0]], letter)[0] - logp(model, [*r["prompt"], r["rejected"][0]], letter)[0]

    moved = [margin(b.model, r) - margin(start, r) for r in DPO_ROWS]
    assert min(moved) > 0.5
    want = sum(tr.dpo_loss(m, 0.0, 0.0, 0.0, tr.DpoConfig().beta) for m in moved) / len(moved)  # the formula that has a test of its own
    assert out.epochs[-1]["val_loss"] == pytest.approx(want, rel=1e-3)
    assert out.epochs[-1]["val_reward_accuracy"] == 1.0


@pytest.mark.parametrize("stage, cfg, rows", [("sft", tr.SftConfig(batch_size=1, epochs=1, learning_rate=5e-3), SFT_ROWS),
                                              ("dpo", tr.DpoConfig(batch_size=1, grad_accum=1, epochs=1, learning_rate=5e-3), DPO_ROWS)])
def test_the_seed_decides_the_order_and_the_same_seed_repeats_the_run(stage, cfg, rows, tmp_path):
    from dataclasses import replace

    a, b, c = (weights(run(stage, replace(cfg, seed=s), tmp_path / str(n), rows, rows)[0].model) for n, s in enumerate((1, 1, 2)))
    assert torch.equal(a, b) and not torch.allclose(a, c, atol=1e-5)
