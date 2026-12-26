"""How a training stage loads the adapter it starts from (`voice.stack`), on a real PEFT model: a tiny random Qwen3 on the CPU, no 4-bit
weights and no GPU. Skipped where torch and peft are not installed, which is where CI runs."""

from __future__ import annotations

import hashlib

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from splinter.voice import stack  # noqa: E402


def tiny():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
    return transformers.Qwen3ForCausalLM(cfg).eval()


IDS = torch.arange(1, 13).reshape(2, 6)


def logits(model):
    with torch.no_grad():
        return model.eval()(input_ids=IDS).logits


@pytest.fixture
def a3(tmp_path):
    """An adapter as `voice.train sft` makes it, with weights that change the output (a fresh LoRA's B matrices are zero)."""
    model = peft.get_peft_model(tiny(), peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.5, target_modules="all-linear", bias="none",
                                                        task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.fill_(0.05)
    model.save_pretrained(str(tmp_path / "a3"))
    return tmp_path / "a3"


def digest(path):
    return hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()


def test_only_the_second_adapter_trains_and_a3s_file_and_weights_stay(a3, tmp_path):
    before, a3_only = digest(a3), logits(peft.PeftModel.from_pretrained(tiny(), str(a3)))
    model = stack.training_model(peft, tiny(), a3, rank=2, alpha=4, dropout=0.05)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(".default." in n for n in trainable)
    assert model.active_adapters == stack.BOTH
    assert model.peft_config["default"].target_modules == model.peft_config["a3"].target_modules and model.peft_config["default"].r == 2
    # the fresh adapter changes nothing yet, and A3's dropout is off even in training mode
    model.train()
    for module in model.modules():
        if isinstance(getattr(module, "lora_dropout", None), torch.nn.ModuleDict):
            module.lora_dropout["default"].p = 0.0
    with torch.no_grad():
        assert torch.allclose(model(input_ids=IDS).logits, a3_only, atol=1e-5)
    a3_weights = {n: p.detach().clone() for n, p in model.named_parameters() if ".a3." in n}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.05)
    for _ in range(3):
        model(input_ids=IDS, labels=IDS).loss.backward()
        opt.step()
        opt.zero_grad()
    assert all(torch.equal(p, a3_weights[n]) for n, p in model.named_parameters() if n in a3_weights)
    trained = logits(model)
    assert not torch.allclose(trained, a3_only, atol=1e-4)

    out = tmp_path / "w1"
    stack.save_second(model, out)
    assert (out / "adapter_model.safetensors").is_file() and (out / "adapter_config.json").is_file() and not (out / "a3").exists()
    assert digest(a3) == before

    # generation loads both, both active, and reproduces what training left
    both = stack.generation_model(peft, tiny(), a3, out)
    assert both.active_adapters == stack.BOTH and not any(p.requires_grad for p in both.parameters())
    assert torch.allclose(logits(both), trained, atol=1e-5)
    # the audit's reference for W1: A3 alone, and back again
    both.base_model.set_adapter([stack.A3], inference_mode=True)
    assert torch.allclose(logits(both), a3_only, atol=1e-5)
    both.base_model.set_adapter(stack.BOTH, inference_mode=True)
    assert torch.allclose(logits(both), trained, atol=1e-5)
    assert digest(a3) == before


def test_the_preference_stage_trains_the_sft_adapter_and_starts_equal_to_its_own_reference(a3):
    reference = logits(peft.PeftModel.from_pretrained(tiny(), str(a3)))
    model = stack.preference_model(peft, tiny(), a3)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    model.train()  # what the training loop runs in: the adapter was made with a dropout of 0.5
    with torch.no_grad():
        assert torch.allclose(model(input_ids=IDS).logits, reference, atol=1e-5)
