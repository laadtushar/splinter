"""A real training run in a second: a tiny random Qwen3 on the CPU, invented rows. What `voice.train.TorchBackend`
does on a GPU, with the 4-bit loading left out. Needs torch, transformers and peft; `need_torch` skips without them, and fails instead
where SPLINTER_REQUIRE_TORCH is set (the CI job `voice`), so a missing library cannot pass for a tested one."""

from __future__ import annotations

import os
import re

import pytest

VOCAB = 256


def need_torch():
    if os.environ.get("SPLINTER_REQUIRE_TORCH"):
        import peft
        import torch
        import transformers
    else:
        torch, peft, transformers = (pytest.importorskip(m) for m in ("torch", "peft", "transformers"))
    return torch, peft, transformers


def tiny(torch, transformers, vocab: int = 64):
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
    return transformers.Qwen3ForCausalLM(cfg).eval()


class Characters:
    """A tokenizer with one id per character. A space belongs to the character after it, as in the real tokenizers (" A" is one id)."""

    pad_token_id = 0

    def __call__(self, text, return_offsets_mapping, add_special_tokens):
        assert return_offsets_mapping and not add_special_tokens
        found = [m.span() for m in re.finditer(r" ?[^ ]| ", text)]
        return {"input_ids": [ord(text[b - 1]) % 128 + 128 * (b - a > 1) for a, b in found], "offset_mapping": found}
