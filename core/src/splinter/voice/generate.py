"""The fine-tuned 4B open model as arm A3's generator (preregistration Amendment 1 item 4; offline generation, Amendment 1l).

`LocalGenerator` implements `twin.generate.Generator`, so A3 is the full Twin pipeline (retrieval, As-of filter, Self-model
brief, style pool, claim checker) with only the generating model swapped: `AskService(generator=LocalGenerator(...))`.

**No claim tags.** A 4B model trained on plain replies tags no claims, so every reply is returned as
`ReplyContract(reply_text=<text>, claims=(), commitments=())`. H2a counts claims with the blinded extractor (Amendment
1c, 1d), never from generator tags, so nothing registered needs them.

**The prompt is a fixed plain template** (`render_prompt`), because Qwen3-4B-Base is a base model and no chat template is
guaranteed: ChatML-style turn markers, which the Qwen3 vocabulary has as tokens, but written out by this file and not read
from the tokenizer. `system` blocks become one system turn, each message one turn of its role, then an open assistant turn the
model completes. The template's exact bytes are described by `TEMPLATE_SPEC`; its sha256 (`TEMPLATE_SHA256`) is recorded in
`Generation.params`. The training export must render its examples with this same template, or the adapter is prompted in a
format it was not trained on (a change to the template changes the sha256 on purpose).

**Decoding** is fixed and registered, never chosen per call: `DEFAULT_DECODING` (temperature, top_p, max_new_tokens, seed;
placeholders until the A3 addendum fixes them), overridable once per run (`decoding=`), every value recorded in `params`. The
seed is applied before every generation, so the same inputs, adapter and seed give the same reply on the same machine.
Output stops at the first end-of-turn marker (`STOP_MARKERS`); an empty reply is a failed generation (`UpstreamError`, as
`ClaudeGenerator`'s invalid-output path raises), never an empty answer shown to a rater.

`params` also carries what the A3 addendum (§7 step 4b) must record: the adapter's sha256, the base model's revision, the
seed and the decoding settings. `usage` holds the token counts and costs nothing (`pricing.LOCAL_MODEL_PREFIX`). The `model`
argument of `generate` (the budget's Claude model for this turn) is ignored: the generating model is the local one.

Heavy imports (torch, transformers, peft) are lazy and live in `HFBackend` only; the backend is a seam (`TextBackend`) so the
tests, and anything without a GPU, inject a fake. Errors never carry prompt or reply text.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..twin.contract import ReplyContract
from ..twin.errors import UpstreamError
from ..twin.generate import Generation
from ..twin.pricing import LOCAL_MODEL_PREFIX, Usage

TEMPLATE_VERSION = "plain-chatml-v1"
TEMPLATE_SPEC = {
    "version": TEMPLATE_VERSION,
    "turn_open": "<|im_start|>{role}\n",
    "turn_close": "<|im_end|>\n",
    "system_join": "\n\n",  # the text of every system block, in order, one system turn
    "assistant_open": "<|im_start|>assistant\n",  # the prompt ends here; the model writes the reply
}
TEMPLATE_SHA256 = hashlib.sha256(json.dumps(TEMPLATE_SPEC, sort_keys=True).encode()).hexdigest()
STOP_MARKERS = ("<|im_end|>", "<|im_start|>", "<|endoftext|>")  # the reply ends at the first one found

DEFAULT_DECODING = {"temperature": 0.7, "top_p": 0.9, "max_new_tokens": 512, "seed": 20261221}  # placeholders: the A3 addendum registers them
UNPINNED = "unpinned"


def _text(content: Any) -> str:
    """The text of a message or system block: a string, or Messages-API content blocks (`{"type": "text", "text": ...}`)."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, Sequence) and all(isinstance(b, dict) and isinstance(b.get("text"), str) for b in content):
        return "\n".join(b["text"] for b in content)
    raise UpstreamError("the prompt holds a block with no text")


def render_prompt(system: Sequence[Any], messages: Sequence[dict]) -> str:
    """The model's prompt: one system turn, one turn per message, then the open assistant turn (see the module docstring)."""
    t = TEMPLATE_SPEC
    out = []
    sys_text = t["system_join"].join(_text(b) for b in system)
    if sys_text:
        out.append(t["turn_open"].format(role="system") + sys_text + t["turn_close"])
    for m in messages:
        out.append(t["turn_open"].format(role=m["role"]) + _text(m["content"]) + t["turn_close"])
    return "".join(out) + t["assistant_open"]


def cut_reply(raw: str) -> str:
    """The reply: `raw` up to the first end-of-turn marker, stripped."""
    end = min((i for i in (raw.find(m) for m in STOP_MARKERS) if i >= 0), default=len(raw))
    return raw[:end].strip()


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


ADAPTER_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def adapter_sha256(adapter: str | os.PathLike) -> str:
    """The adapter's sha256: its weights file (`adapter_model.safetensors`, else `adapter_model.bin`) when `adapter` is a
    directory, or the file itself."""
    p = Path(adapter)
    if p.is_dir():
        for name in ADAPTER_FILES:
            if (p / name).is_file():
                return file_sha256(p / name)
        raise ValueError(f"the adapter directory holds none of {ADAPTER_FILES}")
    if not p.is_file():
        raise ValueError("the adapter path is not a file or directory")
    return file_sha256(p)


_COMMIT_RE = re.compile(r"[0-9a-f]{40}")


def _download_metadata_commit(model_dir: Path) -> str | None:
    """The commit hash `huggingface_hub` records for a `local_dir` download: the first line of
    `<local_dir>/.cache/huggingface/download/config.json.metadata` (then the etag and a timestamp). None when the file is missing
    or its first line is not 40 lowercase hex characters."""
    meta = model_dir / ".cache" / "huggingface" / "download" / "config.json.metadata"
    try:
        first = meta.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, UnicodeDecodeError, IndexError):
        return None
    return first if _COMMIT_RE.fullmatch(first) else None


def base_revision(base_model: str | os.PathLike) -> str:
    """The base model's revision, whenever one is knowable from disk: the commit hash of a Hugging Face cache snapshot directory
    (`.../snapshots/<hash>`), else the one `huggingface_hub` wrote beside a `local_dir` download (`config.json.metadata`), else the
    `_commit_hash` its `config.json` carries, else "unpinned"."""
    p = Path(base_model)
    if p.parent.name == "snapshots" and len(p.name) >= 40:
        return p.name
    h = _download_metadata_commit(p)
    if h:
        return h
    cfg = p / "config.json"
    if cfg.is_file():
        try:
            h = json.loads(cfg.read_text(encoding="utf-8")).get("_commit_hash")
        except ValueError:
            h = None
        if isinstance(h, str) and h:
            return h
    return UNPINNED


def checked_decoding(decoding: dict | None) -> dict:
    """`DEFAULT_DECODING` with `decoding` laid over it; an unknown key or a value of the wrong kind is refused."""
    out = dict(DEFAULT_DECODING) | dict(decoding or {})
    extra = sorted(set(out) - set(DEFAULT_DECODING))
    if extra:
        raise ValueError(f"unknown decoding settings {extra}; known: {sorted(DEFAULT_DECODING)}")
    for k in ("temperature", "top_p"):
        if isinstance(out[k], bool) or not isinstance(out[k], (int, float)):
            raise ValueError(f"decoding {k} must be a number")
    for k in ("max_new_tokens", "seed"):
        if isinstance(out[k], bool) or not isinstance(out[k], int):
            raise ValueError(f"decoding {k} must be an integer")
    if out["temperature"] < 0 or not 0 < out["top_p"] <= 1 or out["max_new_tokens"] < 1:
        raise ValueError("decoding needs temperature >= 0, 0 < top_p <= 1 and max_new_tokens >= 1")
    return out


@dataclass(frozen=True)
class Completion:
    text: str  # as decoded, end-of-turn marker included when the model wrote one
    input_tokens: int
    output_tokens: int


class TextBackend(Protocol):
    def complete(self, prompt: str, *, max_new_tokens: int, temperature: float, top_p: float, seed: int,
                 stop: Sequence[str]) -> Completion: ...


class LocalGenerator:
    """`twin.generate.Generator` over a local base model and an optional LoRA adapter (module docstring). `backend` is the
    seam: omitted, a `HFBackend` loads `base_model` (and `adapter`) on first use; the tests pass a fake."""

    def __init__(self, base_model: str, adapter: str | None = None, *, backend: TextBackend | None = None, decoding: dict | None = None,
                 load_in_4bit: bool = False):
        self.decoding = checked_decoding(decoding)
        self.adapter_sha256 = adapter_sha256(adapter) if adapter else None
        self.base_model_name = Path(str(base_model).rstrip("/\\")).name
        self.model = f"{LOCAL_MODEL_PREFIX}{self.base_model_name}" + (f"+lora-{self.adapter_sha256[:12]}" if self.adapter_sha256 else "")
        self.params = {"generator": "local", "base_model": self.base_model_name, "base_model_revision": base_revision(base_model),
                       "adapter_sha256": self.adapter_sha256, "load_in_4bit": bool(load_in_4bit), "template": TEMPLATE_VERSION,
                       "template_sha256": TEMPLATE_SHA256, "stop_markers": list(STOP_MARKERS)} | self.decoding
        self._backend = backend
        self._load = (base_model, adapter, load_in_4bit)

    @property
    def backend(self) -> TextBackend:
        if self._backend is None:
            self._backend = HFBackend(*self._load)
        return self._backend

    def provenance(self) -> dict:
        """What a results row records of the generator: its model id and every `params` entry (adapter sha256, base revision, seed ...)."""
        return {"model_id": self.model} | self.params

    def generate(self, system: Sequence[dict], messages: Sequence[dict], *, model: str | None = None) -> Generation:
        system, messages = list(system), list(messages)
        d = self.decoding
        try:
            done = self.backend.complete(render_prompt(system, messages), max_new_tokens=d["max_new_tokens"], temperature=d["temperature"],
                                         top_p=d["top_p"], seed=d["seed"], stop=STOP_MARKERS)
        except UpstreamError:
            raise
        except Exception as e:  # noqa: BLE001 - a model failure is a failed generation, whatever the library raised
            raise UpstreamError(f"generation failed: {type(e).__name__}") from None
        reply = cut_reply(done.text)
        if not reply:
            raise UpstreamError("generation returned no usable answer (empty reply)")
        usage = Usage(input_tokens=int(done.input_tokens), output_tokens=int(done.output_tokens))
        return Generation(ReplyContract(reply_text=reply, claims=(), commitments=()), usage, self.model, dict(self.params),
                          {"system": system, "messages": messages})


class HFBackend:
    """Hugging Face transformers (+ peft for the adapter), loaded on construction; torch and friends import here only.
    Greedy when temperature is 0. The seed is set before each call (`torch.manual_seed` also seeds CUDA)."""

    def __init__(self, base_model: str, adapter: str | None = None, load_in_4bit: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kw: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.model = AutoModelForCausalLM.from_pretrained(base_model, **kw)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def complete(self, prompt: str, *, max_new_tokens: int, temperature: float, top_p: float, seed: int, stop: Sequence[str]) -> Completion:
        torch, tok = self._torch, self.tokenizer
        torch.manual_seed(seed)
        enc = tok(prompt, return_tensors="pt").to(self.model.device)
        sample = temperature > 0
        kw: dict[str, Any] = {"do_sample": sample, "max_new_tokens": max_new_tokens, "stop_strings": list(stop), "tokenizer": tok,
                              "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id}
        if sample:
            kw |= {"temperature": temperature, "top_p": top_p}
        with torch.no_grad():
            out = self.model.generate(**enc, **kw)
        new = out[0, enc["input_ids"].shape[1]:]
        return Completion(tok.decode(new, skip_special_tokens=False), int(enc["input_ids"].shape[1]), int(new.shape[0]))
