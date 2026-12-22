"""W1's adapter beside A3's (pre-registration Amendment 1g item 8, Amendment 1z): one PEFT model, two LoRA adapters, both active.

A3's adapter is loaded frozen under the name `a3`; W1's is the second, under PEFT's name `default`, and is the only one that trains or is
saved. The layer's output is the base weight's plus both LoRA deltas, so A3's file is never rewritten and no weight is merged into another
(PEFT v0.22.0 `LoraModel.set_adapter` takes a list of names; `PeftModel.set_adapter` takes one, so the list goes through `base_model`:
https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/model.py, https://github.com/huggingface/peft/blob/v0.22.0/src/peft/peft_model.py).

`peft` is passed in (or imported by the caller), so this module imports without torch.
"""

from __future__ import annotations

import os
from typing import Any

A3 = "a3"
SECOND = "default"  # PEFT saves the adapter named `default` into the directory itself, so W1's files lie like any other adapter's
BOTH = [A3, SECOND]


def training_model(peft: Any, model: Any, a3_adapter: str | os.PathLike, *, rank: int, alpha: int, dropout: float) -> Any:
    """`model` with A3's adapter frozen and a fresh trainable LoRA on the same modules. A3's LoRA dropout is taken out, so A3 does in
    training what it does at generation (`model.train()` would otherwise switch its dropout on)."""
    import torch

    model = peft.PeftModel.from_pretrained(model, str(a3_adapter), adapter_name=A3, is_trainable=False)
    config = peft.LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, target_modules=model.peft_config[A3].target_modules,
                             bias="none", task_type="CAUSAL_LM")
    model.add_adapter(SECOND, config)
    model.base_model.set_adapter(BOTH)  # this makes every active adapter trainable
    model.set_requires_grad(A3, False)
    for module in model.modules():
        drop = getattr(module, "lora_dropout", None)
        if isinstance(drop, torch.nn.ModuleDict) and A3 in drop:
            drop[A3] = torch.nn.Identity()
    return model


def save_second(model: Any, out_dir: str | os.PathLike) -> None:
    """W1's adapter alone: A3's weights are not copied into W1's directory."""
    model.save_pretrained(str(out_dir), selected_adapters=[SECOND])


def generation_model(peft: Any, model: Any, a3_adapter: str | os.PathLike, adapter: str | os.PathLike) -> Any:
    """`model` with both adapters loaded, both active and frozen."""
    model = peft.PeftModel.from_pretrained(model, str(a3_adapter), adapter_name=A3, is_trainable=False)
    model.load_adapter(str(adapter), adapter_name=SECOND, is_trainable=False)
    model.base_model.set_adapter(BOTH, inference_mode=True)
    return model
